"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from erasure_proof.embed import SentenceTransformerEmbedder
from erasure_proof.ingest import index as index_chunks
from erasure_proof.ingest import load_documents, to_chunks
from erasure_proof.stores.qdrant import QdrantStore

app = typer.Typer(no_args_is_help=True, help="Erase a person from a RAG system and prove it.")

QdrantUrl = Annotated[
    str, typer.Option(envvar="QDRANT_URL", help="Qdrant server URL, or ':memory:'.")
]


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
    qdrant_url: QdrantUrl = "http://localhost:6333",
) -> None:
    """Retrieve the chunks a RAG pipeline would answer this question from."""
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url)
    for rank, (chunk, score) in enumerate(store.search(embedder.embed([question])[0], k), 1):
        typer.echo(f"\n#{rank}  score={score:.3f}  {chunk.doc_id}  owner={chunk.owner_id}")
        typer.echo(chunk.text)


if __name__ == "__main__":
    app()
