"""Benchmark commands: `python -m benchmark generate | baseline | find | side | side-erase | physical | reingest | long-docs | names | ner`."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from benchmark.baselines import STRATEGIES
from benchmark.dataset import Dataset, Generator
from benchmark.find_eval import FindResult, evaluate_find, evaluate_locations
from benchmark.measure import Result, measure
from erasure_proof.embed import SentenceTransformerEmbedder
from erasure_proof.ingest import index, to_chunks
from erasure_proof.stores.qdrant import QdrantStore

app = typer.Typer(no_args_is_help=True)
DEFAULT_DATASET = Path("data/dataset")


@app.command()
def generate(
    out: Path = DEFAULT_DATASET,
    seed: int = 7,
    people: int = 50,
    docs: int = 2000,
    staff: int = 20,
    decoys: Annotated[int, typer.Option(help="Namesakes of the first planted people.")] = 5,
    paraphrase: Annotated[
        str | None, typer.Option(help="Ollama model that rewrites the prose, e.g. gemma3:4b.")
    ] = None,
    paraphrase_fillers: bool = False,
) -> None:
    """Write documents.jsonl, ground_truth.jsonl and people.json."""
    paraphraser = None
    if paraphrase:
        from benchmark.paraphrase import OllamaParaphraser

        paraphraser = OllamaParaphraser(model=paraphrase, cache_path=out / "paraphrase_cache.jsonl")
    gen = Generator(seed)
    dataset = gen.generate(
        n_people=people,
        n_docs=docs,
        n_staff=staff,
        n_decoys=decoys,
        paraphraser=paraphraser,
        paraphrase_fillers=paraphrase_fillers,
    )
    dataset.save(out)
    typer.echo(
        f"{len(dataset.documents)} documents, {len(dataset.planted)} planted people, "
        f"{len(dataset.people) - len(dataset.planted)} decoys, "
        f"{len(dataset.appearances)} ground-truth appearances -> {out}"
    )
    if paraphraser:
        typer.echo(f"paraphrase: {gen.paraphrase_stats}")


@app.command()
def baseline(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    strategy: Annotated[list[str], typer.Option(help="Repeat to run several.")] = [  # noqa: B006
        "none",
        "naive",
        "keyword",
        "tool",
        "tool+review",
    ],
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    k: int = 5,
    out: Path = Path("benchmark/results/baselines.json"),
) -> None:
    """Index the dataset, apply each strategy to every planted person, measure what survives."""
    unknown = set(strategy) - STRATEGIES.keys()
    if unknown:
        raise typer.BadParameter(f"unknown strategies: {sorted(unknown)}")

    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    chunks = to_chunks([asdict(d) for d in dataset.documents])
    vectors = embedder.embed([c.text for c in chunks])  # embed once, re-index per strategy
    store = QdrantStore.connect(qdrant_url, collection="benchmark")

    results = []
    for name in strategy:
        index(store, embedder, chunks, vectors)
        info = STRATEGIES[name](store, dataset, embedder)
        results.append(measure(name, store, embedder, dataset, k))
        results[-1].info = info or {}

    _print_table(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")
    typer.echo(f"\nDetails per person -> {out}   (Qdrant: {qdrant_url})")


@app.command("find")
def find_cmd(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    out: Path = Path("benchmark/results/find.json"),
) -> None:
    """Index the dataset, run Find for every planted person, score it against the ground truth."""
    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url, collection="benchmark")
    index(store, embedder, to_chunks([asdict(d) for d in dataset.documents]))

    result = evaluate_find([store], dataset)
    _print_find(result)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    typer.echo(f"\nDetails per person -> {out}   (Qdrant: {qdrant_url})")


def _print_find(r: FindResult, per_person: bool = True) -> None:
    n = r.appearances
    high = sum(p.found_high for p in r.people)
    review = sum(p.found_review for p in r.people)
    typer.echo(f"Find recall (high confidence)  {high}/{n} ({r.recall_high:.0%})")
    typer.echo(f"Find recall (high + review)    {high + review}/{n} ({r.recall_any:.0%})")
    typer.echo(f"False positives, high          {r.fp_high}")
    typer.echo(f"False positives, review        {r.fp_review}")
    typer.echo(f"Review load (documents)        {r.review_load}")
    typer.echo("Recall by how the person is written (high + review):")
    for form, (found, total) in r.recall_by_form().items():
        typer.echo(f"  {form:<14} {found}/{total} ({found / total:.0%})")
    for p in r.people if per_person else []:
        if p.missed or p.fp_high or p.fp_review:
            typer.echo(
                f"  {p.person_id}: missed {p.missed or '-'}  "
                f"fp_high {p.fp_high or '-'}  fp_review {p.fp_review or '-'}"
            )


@app.command()
def side(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    seed: int = 7,
    out: Path = Path("benchmark/results/side_copies.json"),
) -> None:
    """Find over source files, query log and semantic cache, with and without provenance."""
    from benchmark import side_copies

    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url, collection="benchmark")
    index(store, embedder, to_chunks([asdict(d) for d in dataset.documents]))

    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        side_stores = side_copies.build(dataset, store, embedder, Path(tmp), seed)
        stores = [store, *side_stores.stores]
        for provenance in (True, False):
            results = evaluate_locations(stores, dataset, side_stores.truth, provenance)
            label = "with provenance" if provenance else "without provenance (text only)"
            typer.echo(f"\n===== {label}")
            for location, r in results.items():
                name = location.split(":", 1)[0]
                typer.echo(f"\n--- {name}  ({r.appearances} ground-truth appearances)")
                _print_find(r, per_person=False)
            report["provenance" if provenance else "text_only"] = {
                loc.split(":", 1)[0]: r.to_dict() for loc, r in results.items()
            }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(f"\nDetails per person -> {out}")


@app.command("side-erase")
def side_erase_cmd(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    strategy: Annotated[list[str], typer.Option(help="Repeat to run several.")] = [  # noqa: B006
        "none",
        "naive",
        "keyword",
        "tool",
        "tool+review",
    ],
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    seed: int = 7,
    out: Path = Path("benchmark/results/side_erase.json"),
) -> None:
    """Apply each strategy to the vector DB and every side copy, measure what survives per store."""
    from benchmark import side_copies
    from benchmark.side_erase import SIDE_STRATEGIES, full_truth, measure_stores, record_counts

    unknown = set(strategy) - SIDE_STRATEGIES.keys()
    if unknown:
        raise typer.BadParameter(f"unknown strategies: {sorted(unknown)}")

    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    chunks = to_chunks([asdict(d) for d in dataset.documents])
    vectors = embedder.embed([c.text for c in chunks])
    store = QdrantStore.connect(qdrant_url, collection="benchmark")

    report = {}
    for name in strategy:
        with tempfile.TemporaryDirectory() as tmp:
            # Fresh copies per strategy: the same seed rebuilds the same side copies.
            index(store, embedder, chunks, vectors)
            sc = side_copies.build(dataset, store, embedder, Path(tmp), seed)
            all_stores = [store, *sc.stores]
            before = record_counts(all_stores)
            info = SIDE_STRATEGIES[name](store, sc, dataset, embedder) or {}
            rows = measure_stores(
                all_stores, full_truth(store, sc, dataset), before, [sc.cache.location]
            )
        report[name] = {"stores": [r.to_dict() for r in rows], "info": info}

    _print_side_erase(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(f"\nDetails -> {out}   (Qdrant: {qdrant_url})")


def _print_side_erase(report: dict) -> None:
    names = [r["store"] for r in next(iter(report.values()))["stores"]]
    header = ["strategy", *[f"{n} leaked" for n in names], "decoys touched", "all stores"]
    rows = [header]
    for name, rep in report.items():
        cells = [name]
        total = leaked = d_total = d_touched = 0
        for r in rep["stores"]:
            cells.append(f"{r['leaked']}/{r['appearances']} ({r['leak_rate']:.0%})")
            total += r["appearances"]
            leaked += r["leaked"]
            d_total += r["decoys_total"]
            d_touched += r["decoys_touched"]
        cells += [f"{d_touched}/{d_total}", f"{leaked}/{total} ({leaked / total:.0%})"]
        rows.append(cells)
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    for i, row in enumerate(rows):
        typer.echo("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))
        if i == 0:
            typer.echo("  ".join("-" * w for w in widths))
    for name, rep in report.items():
        left = {r["store"]: r["leaked_by_role"] for r in rep["stores"] if r["leaked"]}
        if left and name.startswith("tool"):
            typer.echo(f"{name} leaks by role: {left}")
        if rep["info"]:
            typer.echo(f"{name}: " + ", ".join(f"{k} {v}" for k, v in rep["info"].items()))


@app.command()
def physical(
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = "http://localhost:6333",
    storage: Annotated[
        Path, typer.Option(help="Host folder mounted as /qdrant/storage (docker-compose.yml).")
    ] = Path("data/qdrant"),
    out: Path = Path("benchmark/results/physical.json"),
) -> None:
    """Does a Qdrant delete remove the bytes from disk? Needs the Docker server (017)."""
    from benchmark.physical import run

    scans = run(qdrant_url, storage)
    for s in scans:
        state = "clean" if s.clean else "STILL ON DISK"
        typer.echo(f"\n{s.stage:<32} {state}   ({s.files} files searched)")
        for needle, files in s.found.items():
            typer.echo(f"  {needle:<18} {', '.join(files)}")
    if len(scans) == 1:
        typer.echo("\nControl failed: the canary isn't on disk even before the delete. Stopped.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([asdict(s) | {"clean": s.clean} for s in scans], indent=2), encoding="utf-8"
    )
    typer.echo(f"\nDetails -> {out}")


@app.command()
def reingest(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    out: Path = Path("benchmark/results/reingest.json"),
) -> None:
    """After everyone is erased, upload the dataset again: how much comes back, per gate (018)."""
    from benchmark.reingest import run

    results = run(Dataset.load(dataset_dir))
    header = (
        "re-upload",
        "gate",
        "appearances back",
        "blocked",
        "redacted",
        "review",
        "namesake docs changed",
        "other docs changed",
        "seconds",
    )
    rows = [header] + [
        (
            r.version,
            r.gate,
            f"{r.back}/{r.appearances} ({r.back_rate:.0%})",
            str(r.blocked),
            str(r.redacted),
            str(r.review),
            f"{r.decoy_docs_changed}/{r.decoy_docs}",
            str(r.other_docs_changed),
            f"{r.seconds:.1f}",
        )
        for r in results
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    for i, row in enumerate(rows):
        typer.echo("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))
        if i == 0:
            typer.echo("  ".join("-" * w for w in widths))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")
    typer.echo(f"\nDetails -> {out}")


@app.command("long-docs")
def long_docs(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    out: Path = Path("benchmark/results/long_docs.json"),
) -> None:
    """Long documents, one chunk per paragraph: the tool with and without spreading (019)."""
    from benchmark.long_docs import DOC_KINDS, KINDS, run

    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url, collection="long_docs")
    rows = [
        run(dataset, store, embedder, spread=False),
        run(dataset, store, embedder, spread=True, gender=False),
        run(dataset, store, embedder, spread=True),
    ]
    for r in rows:
        typer.echo(f"\n{r.strategy}  (identifiable / survives / total)")
        for dk in DOC_KINDS:
            cells = [(k, r.cells[f"{dk}/{k}"]) for k in KINDS if f"{dk}/{k}" in r.cells]
            parts = [f"{k}: {a}/{b}/{n}" for k, (a, b, n) in cells]
            typer.echo(f"  {dk:<11}" + "   ".join(parts))
        typer.echo(
            f"  review left {r.review_left}, raised by spread {r.raised_by_spread}, "
            f"complete {r.complete}/{len(dataset.planted)}, "
            f"probe queries leaking {r.queries_leaking}/{r.queries}, "
            f"decoy chunks touched {r.decoy_chunks_touched}, "
            f"relative chunks touched {r.relative_chunks_touched}, "
            f"filler touched {r.filler_chunks_touched}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    typer.echo(f"\nDetails -> {out}")


@app.command("names")
def names_cmd(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    qdrant_url: Annotated[str, typer.Option(envvar="QDRANT_URL")] = ":memory:",
    out: Path = Path("benchmark/results/names_probe.json"),
) -> None:
    """Verify's names probe (012.3c) after a full erasure: every flag judged by ground truth."""
    from benchmark.names_probe import run
    from erasure_proof.verify.names import SpacyNames

    r = run(
        Dataset.load(dataset_dir),
        QdrantStore.connect(qdrant_url, collection="names_probe"),
        SentenceTransformerEmbedder(),
        SpacyNames(),
    )
    typer.echo(f"{r.requests} requests, {r.outputs_checked} probe outputs checked")
    typer.echo(f"requests failed by the names probe: {r.requests_failed_by_names}")
    typer.echo(f"flags: {dict(sorted(r.flags.items()))}")
    typer.echo(f"by language: {dict(sorted(r.by_lang.items()))}")
    typer.echo(
        f"real flags Find had not listed for review: {r.real_missed_by_find} "
        f"{dict(sorted(r.missed_by_form.items()))}"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r.to_dict(), indent=2), encoding="utf-8")
    typer.echo(f"Details -> {out}")


@app.command()
def ner(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    tools: str = "spacy,presidio",
    out: Path = Path("benchmark/results/ner.json"),
) -> None:
    """Compare spaCy and Presidio on the planted names (needs `uv sync --group ner`)."""
    from benchmark.ner_eval import PresidioNER, SpacyNER, evaluate_ner

    dataset = Dataset.load(dataset_dir)
    makers = {"spacy": SpacyNER, "presidio": PresidioNER}
    results = []
    for name in tools.split(","):
        t0 = time.perf_counter()
        rec = makers[name]()
        load = time.perf_counter() - t0
        r = evaluate_ner(dataset, rec)
        results.append(r)
        del rec
        f, n = r.rate(r.found)
        e, _ = r.rate(r.exact)
        typer.echo(f"\n== {name}  (load {load:.0f}s, {r.docs / r.seconds:.0f} docs/s)")
        typer.echo(f"  names found        {f}/{n} ({f / n:.0%}), whole name covered {e}/{n}")
        for lang in ("en", "de"):
            f, n = r.rate(r.found, lang=lang)
            typer.echo(f"  {lang}                 {f}/{n} ({f / n:.0%})")
        forms = sorted({k[1] for k in r.total})
        for form in forms:
            f, n = r.rate(r.found, form=form)
            typer.echo(f"  {form:<18} {f}/{n} ({f / n:.0%})")
        typer.echo(f"  PERSON spans {r.all_spans}, not a known name {r.other_spans}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    typer.echo(f"\nDetails and samples -> {out}")


def _print_table(results: list[Result]) -> None:
    rows = [
        (
            "strategy",
            "appearances leaked",
            f"probe queries leaking (top-{results[0].k})",
            "decoy docs deleted",
            "mention docs deleted",
            "mention text kept",
        )
    ]
    for r in results:
        rows.append(
            (
                r.strategy,
                f"{r.leaked}/{r.appearances} ({r.leak_rate:.0%})",
                f"{r.queries_leaking}/{r.queries} ({r.retrieval_leak_rate:.0%})",
                f"{r.decoy_docs_deleted}/{r.decoy_docs_total}",
                f"{r.mention_docs_deleted}/{r.mention_docs_total}",
                f"{r.mention_text_kept:.0%}",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for i, row in enumerate(rows):
        typer.echo("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)))
        if i == 0:
            typer.echo("  ".join("-" * w for w in widths))
    for r in results:
        if r.info:
            typer.echo(
                f"{r.strategy}: "
                + ", ".join(
                    f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                    for k, v in r.info.items()
                )
            )


# A fixed, public key, only for the committed example. Real runs read the company's key from
# ERASURE_PROOF_CONTENT_KEY (005); never use this one.
DEMO_CONTENT_KEY = bytes.fromhex("de" * 32)


@app.command("example-report")
def example_report(
    dataset_dir: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    person: Annotated[int, typer.Option(help="Index into the planted people.")] = 0,
    seed: int = 7,
    out_dir: Path = Path("docs"),
) -> None:
    """Erase one synthetic person from all four stores, no reviewer, and write the report."""
    from benchmark import side_copies
    from benchmark.find_eval import request_profile
    from erasure_proof import report
    from erasure_proof.pipeline import erase_person

    dataset = Dataset.load(dataset_dir)
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(":memory:", collection="benchmark")
    index(store, embedder, to_chunks([asdict(d) for d in dataset.documents]))
    p = dataset.planted[person]
    profile = request_profile(p)
    # A relative, gitignored folder, so the committed report shows no local absolute path.
    work = Path("data/runtime/example")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    sc = side_copies.build(dataset, store, embedder, work, seed)
    run = erase_person(
        profile,
        [store, *sc.stores],
        store,
        embedder,
        content_hash=report.content_hasher(DEMO_CONTENT_KEY),
    )
    r = report.from_run(
        run,
        profile,
        "DSR-EXAMPLE-0001",
        vectors_location=store.location,
        has_content_key=True,
        operator="dpo-team@example-company",  # T2: never the login of whoever regenerates it
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "example-report.jsonl"
    path.unlink(missing_ok=True)  # the example is regenerated, unlike a real closed report
    r.write(out_dir).rename(path)
    path.with_suffix(".confirmation.txt").write_text(report.confirmation(r), encoding="utf-8")
    counts: dict[str, int] = {}
    for e in r.entries:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    typer.echo(f"{path}: {counts}  complete={run.complete}  root {r.root}")


if __name__ == "__main__":
    app()
