"""Benchmark commands: `python -m benchmark generate | baseline | find | side | ner`."""

from __future__ import annotations

import json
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


if __name__ == "__main__":
    app()
