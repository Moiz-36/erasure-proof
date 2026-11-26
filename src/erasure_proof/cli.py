"""Command-line interface."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from erasure_proof.embed import SentenceTransformerEmbedder
from erasure_proof.find import Hit, find
from erasure_proof.generate import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaGenerator
from erasure_proof.ingest import index as index_chunks
from erasure_proof.ingest import load_documents, to_chunks
from erasure_proof.profile import Profile
from erasure_proof.stores.base import Store
from erasure_proof.stores.files import SourceFileStore
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.query_log import QueryLogStore
from erasure_proof.stores.semantic_cache import SemanticCache

app = typer.Typer(no_args_is_help=True, help="Erase a person from a RAG system and prove it.")

QdrantUrl = Annotated[
    str, typer.Option(envvar="QDRANT_URL", help="Qdrant server URL, or ':memory:'.")
]
QueryLogPath = Annotated[Path, typer.Option(help="JSONL file where `ask` logs every question.")]
CacheCollection = Annotated[str, typer.Option(help="Qdrant collection used as semantic cache.")]

DEFAULT_QUERY_LOG = Path("data/runtime/query_log.jsonl")
DEFAULT_CACHE = "semantic_cache"


@app.command()
def index(
    dataset: Annotated[Path, typer.Argument()] = Path("data/dataset/documents.jsonl"),
    qdrant_url: QdrantUrl = "http://localhost:6333",
) -> None:
    """Embed the dataset and load it into Qdrant."""
    chunks = to_chunks(load_documents(dataset))
    store = QdrantStore.connect(qdrant_url)
    index_chunks(store, SentenceTransformerEmbedder(), chunks)
    typer.echo(f"Indexed {store.count()} chunks into {store.location}")


@app.command()
def ask(
    question: str,
    k: Annotated[int, typer.Option(help="How many chunks to retrieve.")] = 5,
    answer: Annotated[
        bool, typer.Option(help="Generate an answer with a local Ollama model.")
    ] = True,
    user_id: Annotated[
        str | None, typer.Option(help="Who is asking, e.g. a customer ID. Logged with the query.")
    ] = None,
    log: Annotated[bool, typer.Option(help="Write the question to the query log.")] = True,
    cache: Annotated[bool, typer.Option(help="Use and fill the semantic cache.")] = True,
    model: Annotated[str, typer.Option(envvar="OLLAMA_MODEL")] = DEFAULT_MODEL,
    ollama_url: Annotated[str, typer.Option(envvar="OLLAMA_URL")] = DEFAULT_OLLAMA_URL,
    qdrant_url: QdrantUrl = "http://localhost:6333",
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    cache_collection: CacheCollection = DEFAULT_CACHE,
) -> None:
    """Answer a question the way the RAG pipeline would, and show the chunks it used.

    Like a real deployment, this leaves copies behind: the question goes into the query log,
    and the answer into the semantic cache together with the chunk IDs it was built from.
    """
    if log:
        QueryLogStore(query_log).append(question, user_id)

    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url)
    vector = embedder.embed([question])[0]

    semantic_cache = SemanticCache(store.client, cache_collection) if cache and answer else None
    if semantic_cache is not None:
        cached = semantic_cache.lookup(vector)
        if cached is not None:
            typer.echo(
                f"Cache hit ({cached.chunk_id}), built from {cached.metadata['derived_from']}"
            )
            typer.echo(cached.text)
            return

    hits = store.search(vector, k)
    for rank, (chunk, score) in enumerate(hits, 1):
        typer.echo(f"\n[{rank}]  score={score:.3f}  {chunk.doc_id}  owner={chunk.owner_id}")
        typer.echo(chunk.text)
    if answer:
        generator = OllamaGenerator(model=model, url=ollama_url)
        try:
            text = generator.answer(question, [chunk for chunk, _ in hits])
        except RuntimeError as e:
            raise typer.BadParameter(str(e), param_hint="--ollama-url") from e
        typer.echo(f"\nAnswer ({model}):\n{text}")
        if semantic_cache is not None:
            semantic_cache.ensure(len(vector))
            semantic_cache.put(
                f"c-{uuid.uuid4().hex[:12]}", question, vector, text, [c.chunk_id for c, _ in hits]
            )


@app.command("find")
def find_cmd(
    first_name: Annotated[str | None, typer.Option(help="Needs --last-name.")] = None,
    last_name: str | None = None,
    email: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    phone: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    iban: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    customer_id: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    qdrant_url: QdrantUrl = "http://localhost:6333",
    collection: Annotated[str, typer.Option(help="Qdrant collection with the chunks.")] = (
        "documents"
    ),
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    sources: Annotated[
        Path | None, typer.Option(help="Folder with the source documents (*.txt).")
    ] = None,
    show_matches: Annotated[
        bool, typer.Option(help="Print the matched text. It is personal data; off by default.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print hits as JSON lines.")] = False,
) -> None:
    """Find every trace of one person in the vector store, cache, query log and source files.

    Read-only. "high" hits are what Erase will act on; "review" hits need a person to decide
    (DECISIONS.md 009). Without --show-matches the output names where the person was found and
    by which rule, but not the text itself.
    """
    try:
        profile = Profile(
            first_name=first_name,
            last_name=last_name,
            emails=email or [],
            phones=phone or [],
            ibans=iban or [],
            customer_ids=customer_id or [],
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    vectors = QdrantStore.connect(qdrant_url, collection)
    if not vectors.client.collection_exists(collection):
        raise typer.BadParameter(f"no collection {collection!r} at {qdrant_url}; run `index`")
    stores: list[Store] = [vectors]
    semantic_cache = SemanticCache(vectors.client, cache_collection)
    if semantic_cache.exists():
        stores.append(semantic_cache)
    if query_log.exists():
        stores.append(QueryLogStore(query_log))
    if sources is not None:
        if not sources.is_dir():
            raise typer.BadParameter(f"{sources} is not a folder", param_hint="--sources")
        stores.append(SourceFileStore(sources))

    hits = find(profile, stores)
    if as_json:
        for h in hits:
            row = {
                "location": h.location,
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "source": h.source,
                "kind": h.kind,
                "rule": h.rule,
                "span": h.span,
                "confidence": h.confidence,
            }
            if show_matches:
                row["matched_text"] = h.matched_text
            typer.echo(json.dumps(row, ensure_ascii=False))
        return
    _print_hits(hits, [s.location for s in stores], show_matches)


def _print_hits(hits: list[Hit], locations: list[str], show_matches: bool) -> None:
    # One line per record: its best confidence and every rule that matched in it.
    records: dict[tuple[str, str], list[Hit]] = {}
    for h in hits:
        records.setdefault((h.location, h.chunk_id), []).append(h)

    typer.echo(f"Searched: {', '.join(locations)}")
    for location in locations:
        mine = {k: v for k, v in records.items() if k[0] == location}
        levels = Counter(_best(v) for v in mine.values())
        typer.echo(f"  {location:<40} {levels['high']:>4} high  {levels['review']:>4} review")
    if not records:
        typer.echo("\nNo traces found.")
        return
    for level in ("high", "review"):
        rows = [(k, v) for k, v in records.items() if _best(v) == level]
        if not rows:
            continue
        typer.echo(f"\n{level.upper()} ({len(rows)})")
        for (location, chunk_id), hs in sorted(rows):
            rules = ", ".join(sorted({f"{h.kind}/{h.rule}" for h in hs}))
            typer.echo(f"  {location}  {chunk_id}  [{rules}]")
            if show_matches:
                for h in hs:
                    if h.matched_text:
                        typer.echo(f"      {h.span}  {h.matched_text}")


def _best(hits: list[Hit]) -> str:
    return "high" if any(h.confidence == "high" for h in hits) else "review"


if __name__ == "__main__":
    app()
