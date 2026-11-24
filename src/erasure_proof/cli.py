"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from erasure_proof.embed import SentenceTransformerEmbedder
from erasure_proof.generate import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaGenerator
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
    answer: Annotated[
        bool, typer.Option(help="Generate an answer with a local Ollama model.")
    ] = True,
    model: Annotated[str, typer.Option(envvar="OLLAMA_MODEL")] = DEFAULT_MODEL,
    ollama_url: Annotated[str, typer.Option(envvar="OLLAMA_URL")] = DEFAULT_OLLAMA_URL,
    qdrant_url: QdrantUrl = "http://localhost:6333",
) -> None:
    """Answer a question the way the RAG pipeline would, and show the chunks it used."""
    embedder = SentenceTransformerEmbedder()
    store = QdrantStore.connect(qdrant_url)
    hits = store.search(embedder.embed([question])[0], k)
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


if __name__ == "__main__":
    app()
