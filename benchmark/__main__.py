"""Benchmark commands: `python -m benchmark generate | baseline | find`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from benchmark.baselines import STRATEGIES
from benchmark.dataset import Dataset, Generator
from benchmark.find_eval import FindResult, evaluate_find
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
        STRATEGIES[name](store, dataset.planted)
        results.append(measure(name, store, embedder, dataset, k))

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


def _print_find(r: FindResult) -> None:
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
    for p in r.people:
        if p.missed or p.fp_high or p.fp_review:
            typer.echo(
                f"  {p.person_id}: missed {p.missed or '-'}  "
                f"fp_high {p.fp_high or '-'}  fp_review {p.fp_review or '-'}"
            )


def _print_table(results: list[Result]) -> None:
    rows = [
        (
            "strategy",
            "appearances leaked",
            f"probe queries leaking (top-{results[0].k})",
            "decoy docs deleted",
            "mention docs deleted",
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
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for i, row in enumerate(rows):
        typer.echo("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)))
        if i == 0:
            typer.echo("  ".join("-" * w for w in widths))


if __name__ == "__main__":
    app()
