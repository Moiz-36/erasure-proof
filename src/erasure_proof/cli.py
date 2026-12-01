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
DEFAULT_SUPPRESSION = Path("data/runtime/suppression.jsonl")
DEFAULT_REPORTS = Path("data/runtime/reports")
SuppressionPath = Annotated[
    Path,
    typer.Option(
        help="Suppression list of erased people (DECISIONS.md 018). Its key file sits beside it."
    ),
]


@app.command()
def index(
    dataset: Annotated[Path, typer.Argument()] = Path("data/dataset/documents.jsonl"),
    qdrant_url: QdrantUrl = "http://localhost:6333",
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Embed the dataset and load it into Qdrant, screened against the suppression list.

    Anyone erased before stays erased: their documents are blocked, their strong identifiers
    redacted, and name-only matches indexed but listed for review (DECISIONS.md 018).
    """
    from erasure_proof.suppress import SuppressionList, screen

    chunks = to_chunks(load_documents(dataset))
    gates = SuppressionList(suppression).gates()
    if gates:
        s = screen(chunks, gates)
        chunks = s.index
        typer.echo(
            f"Suppression list ({len(gates)} erased): {len(s.blocked)} blocked, "
            f"{len(s.redacted)} redacted, {len(s.review)} for review"
        )
        for chunk_id in s.review:
            typer.echo(f"  review  {chunk_id}  (a name of an erased person, no strong identifier)")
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

    semantic_cache = (
        SemanticCache(store.client, cache_collection, derived_location=store.location)
        if cache and answer
        else None
    )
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
    gender: Annotated[
        str | None,
        typer.Option(help="'f' or 'm', from the CRM. Keeps other-gender salutations in review."),
    ] = None,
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
    profile = _profile(first_name, last_name, email, phone, iban, customer_id, gender)
    _, stores = _stores(qdrant_url, collection, cache_collection, query_log, sources)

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


def _profile(first_name, last_name, email, phone, iban, customer_id, gender) -> Profile:
    try:
        return Profile(
            first_name=first_name,
            last_name=last_name,
            emails=email or [],
            phones=phone or [],
            ibans=iban or [],
            customer_ids=customer_id or [],
            gender=gender,
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e


def _stores(
    qdrant_url: str,
    collection: str,
    cache_collection: str,
    query_log: Path,
    sources: Path | None,
) -> tuple[QdrantStore, list[Store]]:
    """The vector store plus every side copy that exists."""
    vectors = QdrantStore.connect(qdrant_url, collection)
    if not vectors.client.collection_exists(collection):
        raise typer.BadParameter(f"no collection {collection!r} at {qdrant_url}; run `index`")
    stores: list[Store] = [vectors]
    semantic_cache = SemanticCache(
        vectors.client, cache_collection, derived_location=vectors.location
    )
    if semantic_cache.exists():
        stores.append(semantic_cache)
    if query_log.exists():
        stores.append(QueryLogStore(query_log))
    if sources is not None:
        if not sources.is_dir():
            raise typer.BadParameter(f"{sources} is not a folder", param_hint="--sources")
        stores.append(SourceFileStore(sources))
    return vectors, stores


@app.command("erase")
def erase_cmd(
    first_name: Annotated[str | None, typer.Option(help="Needs --last-name.")] = None,
    last_name: str | None = None,
    email: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    phone: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    iban: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    customer_id: Annotated[list[str] | None, typer.Option(help="Repeat for several.")] = None,
    gender: Annotated[
        str | None,
        typer.Option(help="'f' or 'm', from the CRM. Keeps other-gender salutations in review."),
    ] = None,
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually erase. Without it, only the plan is shown.")
    ] = False,
    answers: Annotated[
        bool, typer.Option(help="Also check generated answers in the retrieval probe (Ollama).")
    ] = False,
    names: Annotated[
        bool,
        typer.Option(
            help="Independent names probe with spaCy (needs `uv sync --group ner`). See 012."
        ),
    ] = False,
    model: Annotated[str, typer.Option(envvar="OLLAMA_MODEL")] = DEFAULT_MODEL,
    ollama_url: Annotated[str, typer.Option(envvar="OLLAMA_URL")] = DEFAULT_OLLAMA_URL,
    qdrant_url: QdrantUrl = "http://localhost:6333",
    collection: Annotated[str, typer.Option(help="Qdrant collection with the chunks.")] = (
        "documents"
    ),
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    sources: Annotated[
        Path | None, typer.Option(help="Folder with the source documents (*.txt).")
    ] = None,
    suppress: Annotated[
        bool, typer.Option(help="Add the person to the suppression list after erasing.")
    ] = True,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
    ticket: Annotated[
        str | None,
        typer.Option(help="The company's request ticket ID. Required with --apply (report, 005)."),
    ] = None,
    report_dir: Annotated[Path, typer.Option(help="Where deletion reports are written.")] = (
        DEFAULT_REPORTS
    ),
) -> None:
    """Erase one person: Find, then delete or redact, then Verify (DECISIONS.md 014, 015).

    A dry run by default: it prints what would be deleted, redacted or invalidated, per store.
    Pass --apply to do it. Review hits (a name with no strong identifier) are never touched.
    """
    from erasure_proof import erase as erase_mod
    from erasure_proof.pipeline import erase_person

    profile = _profile(first_name, last_name, email, phone, iban, customer_id, gender)
    vectors, stores = _stores(qdrant_url, collection, cache_collection, query_log, sources)
    lossless = [s.location for s in stores if getattr(s, "lossless_delete", False)]

    if not apply:
        p = erase_mod.extend_to_documents(erase_mod.plan(find(profile, stores), lossless), stores)
        ids = [s.chunk_id for s in p.steps if s.location == vectors.location]
        p = erase_mod.ask_near_copies(p, vectors.location, vectors.get_vectors(ids))
        _print_plan(p)
        typer.echo("\nDry run: nothing changed. Pass --apply to erase.")
        return

    if not ticket:
        raise typer.BadParameter(
            "--apply writes a deletion report: pass --ticket", param_hint="--ticket"
        )
    from erasure_proof import report

    key = report.content_key()
    generator = None
    if answers:
        generator = OllamaGenerator(model=model, url=ollama_url)
        try:
            generator.check()  # before anything is deleted
        except RuntimeError as e:
            raise typer.BadParameter(str(e), param_hint="--ollama-url") from e
    recogniser = None
    if names:
        try:
            from erasure_proof.verify.names import SpacyNames

            recogniser = SpacyNames()
        except (ImportError, OSError) as e:
            raise typer.BadParameter(f"--names needs spaCy and its models: {e}") from e
    run = erase_person(
        profile,
        stores,
        vectors,
        SentenceTransformerEmbedder(),
        generator=generator,
        names=recogniser,
        content_hash=report.content_hasher(key) if key else None,
    )
    for i, r in enumerate(run.rounds, 1):
        typer.echo(f"\n== Round {i}")
        _print_plan(r.plan)
        if r.applied.stale:
            typer.echo(f"  {len(r.applied.stale)} records changed since Find; retried next round")
        for probe in r.verification.probes:
            typer.echo(
                f"  verify {probe.name:<12} {probe.status.upper():<5} ({probe.checked} checked)"
            )
            for d in probe.details[:10]:
                typer.echo(f"      {d}")
    state = "COMPLETE" if run.complete else "INCOMPLETE: needs a human"
    typer.echo(f"\n{state} after {len(run.rounds)} round(s), {run.seconds:.1f}s")

    # Physical deletion (017): what compaction did, and what it can't reach.
    for location, status in run.physical.items():
        typer.echo(f"  disk      {location}: {status}")
        for name in run.snapshots.get(location, []):
            typer.echo(f"  snapshot  {location}: {name} may predate this erasure; delete it")
    if run.physical:
        typer.echo(
            "  The write-ahead log keeps the original writes until later writes rotate it out "
            "(wal_capacity_mb, 32 MB by default)."
        )
    if suppress:
        from erasure_proof.suppress import SuppressionList

        SuppressionList(suppression).add(profile)
        typer.echo(f"  Added to the suppression list ({suppression}): re-uploads are screened.")

    try:
        r = report.from_run(
            run,
            profile,
            ticket,
            vectors_location=vectors.location,
            has_content_key=key is not None,
            id_key=key,  # 005.4: the content key, so the company can confirm which file it was
        )
    except report.ReportError as e:
        # The erasure itself has already happened; only the report was refused.
        typer.echo(f"\nThe erasure ran, but no deletion report was written: {e}", err=True)
        raise typer.Exit(1) from e
    path = r.write(report_dir)
    (path.with_suffix(".confirmation.txt")).write_text(report.confirmation(r), encoding="utf-8")
    typer.echo(f"\nDeletion report: {path}")
    typer.echo(f"Root hash: {r.root}")
    typer.echo(
        "Send the root hash with the erasure confirmation, to the person and the DPO "
        f"(text in {path.with_suffix('.confirmation.txt').name}). The report is now closed."
    )
    if key is None:
        typer.echo(f"  No content hashes: set {report.CONTENT_KEY_ENV} (listed as a gap).")


@app.command("verify-report")
def verify_report_cmd(
    path: Path,
    root: Annotated[
        str | None, typer.Option(help="The root hash that was sent out with the confirmation.")
    ] = None,
) -> None:
    """Check a deletion report's hash chain, and with --root that it is the original."""
    from erasure_proof.report import verify_report

    v = verify_report(path, root)
    for problem in v.problems:
        typer.echo(f"  PROBLEM  {problem}")
    if v.ok:
        what = (
            "and matches the root sent out" if root else "(pass --root to check it's the original)"
        )
        typer.echo(f"OK: {v.entries} entries, chain intact {what}. Root {v.root}")
    if v.previous_root:
        typer.echo(f"Follow-up of a report with root {v.previous_root}")
    raise typer.Exit(0 if v.ok else 1)


@app.command("followup")
def followup_cmd(
    previous: Path,
    event: Annotated[
        list[str],
        typer.Option(
            help="kind=ref, e.g. snapshot_deleted=snap-2026-11-01. IDs only, no personal data."
        ),
    ],
    report_dir: Annotated[Path, typer.Option(help="Where deletion reports are written.")] = (
        DEFAULT_REPORTS
    ),
) -> None:
    """Record events after a report was closed (a backup expired) in a new follow-up report."""
    from erasure_proof import report

    prev = report.verify_report(previous)
    if not prev.ok:
        raise typer.BadParameter(f"{previous} does not verify: {prev.problems}")
    events = []
    for e in event:
        kind, _, ref = e.partition("=")
        events.append({"kind": kind.strip(), "ref": ref.strip()})
    r = report.followup(prev, events)
    path = r.write(report_dir)
    typer.echo(f"Follow-up report: {path}")
    typer.echo(f"Root hash: {r.root} (send it like the first one)")


@app.command("rotate-suppression-key")
def rotate_suppression_key(suppression: SuppressionPath = DEFAULT_SUPPRESSION) -> None:
    """Start a new suppression key version. Old versions stay: their entries can't be re-hashed."""
    from erasure_proof.suppress import SuppressionList

    try:
        version = SuppressionList(suppression).rotate_key()
    except RuntimeError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"New entries now use key version {version}; older versions are kept for matching.")


def _print_plan(p) -> None:
    for (location, action), n in sorted(p.counts().items()):
        typer.echo(f"  {action:<10} {n:>4}  {location}")
    review = {(h.location, h.chunk_id) for h in p.review}
    typer.echo(f"  {'review':<10} {len(review):>4}  (left for a human)")
    for q in p.questions:
        typer.echo(
            f"  ask        {q.location} {q.chunk_id}: near-copy of {q.copy_of} "
            f"(score {q.score:.2f}). Redacted; delete the whole document? Kept unless you do."
        )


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
