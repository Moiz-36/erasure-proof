"""Command-line interface.

Output goes through `ui.console()` (rich): colour and spinners in a terminal, plain unwrapped
text when piped. Anything that comes from the data (chunk text, IDs, rules like "[email/exact]")
is printed with markup off, so rich never reads it as a style tag.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
import warnings
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from erasure_proof import ui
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

# qdrant-client warns on every connection it can't version-check; when Qdrant is down that is
# noise above the one-line error (or doctor's table) that already says so.
warnings.filterwarnings("ignore", message="Failed to obtain server version")

app = typer.Typer(
    no_args_is_help=True,
    help="Erase a person from a RAG system and prove it.\n\nNew here? Run `erasure-proof doctor`.",
)

# ---- shared options, grouped into --help panels ---------------------------------------------

PERSON = "Person (at least one strong identifier, or first + last name)"
ERASE = "Erase"
REPORT = "Report"
OLLAMA = "Ollama"
DATA = "Where data lives"

DEFAULT_QUERY_LOG = Path("data/runtime/query_log.jsonl")
DEFAULT_CACHE = "semantic_cache"
DEFAULT_SUPPRESSION = Path("data/runtime/suppression.jsonl")
DEFAULT_REPORTS = Path("data/runtime/reports")

FirstName = Annotated[str | None, typer.Option(help="Needs --last-name.", rich_help_panel=PERSON)]
LastName = Annotated[str | None, typer.Option(rich_help_panel=PERSON)]
Emails = Annotated[
    list[str] | None, typer.Option(help="Repeat for several.", rich_help_panel=PERSON)
]
Phones = Emails
Ibans = Emails
CustomerIds = Emails
Gender = Annotated[
    str | None,
    typer.Option(
        help="'f' or 'm', from the CRM. Keeps other-gender salutations in review.",
        rich_help_panel=PERSON,
    ),
]

QdrantUrl = Annotated[
    str,
    typer.Option(
        envvar="QDRANT_URL", help="Qdrant server URL, or ':memory:'.", rich_help_panel=DATA
    ),
]
Collection = Annotated[
    str, typer.Option(help="Qdrant collection with the chunks.", rich_help_panel=DATA)
]
QueryLogPath = Annotated[
    Path, typer.Option(help="JSONL file where `ask` logs every question.", rich_help_panel=DATA)
]
CacheCollection = Annotated[
    str, typer.Option(help="Qdrant collection used as semantic cache.", rich_help_panel=DATA)
]
Sources = Annotated[
    Path | None,
    typer.Option(help="Folder with the source documents (*.txt).", rich_help_panel=DATA),
]
SuppressionPath = Annotated[
    Path,
    typer.Option(
        help="Suppression list of erased people (DECISIONS.md 018). Its key file sits beside it.",
        rich_help_panel=DATA,
    ),
]
ReportDir = Annotated[
    Path, typer.Option(help="Where deletion reports are written.", rich_help_panel=REPORT)
]
Model = Annotated[str, typer.Option(envvar="OLLAMA_MODEL", rich_help_panel=OLLAMA)]
OllamaUrl = Annotated[str, typer.Option(envvar="OLLAMA_URL", rich_help_panel=OLLAMA)]

LOCAL_QDRANT = "http://localhost:6333"


# ---- commands --------------------------------------------------------------------------------


@app.command()
def doctor(
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    collection: Collection = "documents",
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
    model: Model = DEFAULT_MODEL,
    ollama_url: OllamaUrl = DEFAULT_OLLAMA_URL,
) -> None:
    """Check the setup: Qdrant, the collections, keys, the suppression list, Ollama, spaCy.

    Read-only. Exits 1 if something an erasure needs is broken; optional parts only warn.
    """
    from erasure_proof import doctor as doc

    c = ui.console()
    with ui.working(c, "Checking..."):
        checks = doc.run_checks(
            qdrant_url, collection, cache_collection, query_log, suppression, model, ollama_url
        )
    t = ui.table("", "check", "result", "fix")
    for ch in checks:
        t.add_row(
            f"[{ui.STYLE[ch.status]}]{ui.symbol(ch.status, c)}[/]",
            escape(ch.name),
            escape(ch.detail),
            f"[dim]{escape(ch.fix)}[/]",
        )
    c.print(t)
    counts = Counter(ch.status for ch in checks)
    if doc.failed(checks):
        c.print(f"\n[bold red]Not ready[/]: {counts['fail']} failed, {counts['warn']} warnings.")
        raise typer.Exit(1)
    c.print(f"\n[green]Ready[/] ({counts['warn']} warnings: optional parts).")


@app.command(
    epilog="Example:  erasure-proof index data/dataset/documents.jsonl",
)
def index(
    dataset: Annotated[Path, typer.Argument()] = Path("data/dataset/documents.jsonl"),
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Embed the dataset and load it into Qdrant, screened against the suppression list.

    Anyone erased before stays erased: their documents are blocked, their strong identifiers
    redacted, and name-only matches indexed but listed for review (DECISIONS.md 018).
    """
    from erasure_proof.suppress import SuppressionList, screen

    if not dataset.exists():
        raise typer.BadParameter(
            f"{dataset} does not exist. Make the synthetic one: uv run python -m benchmark generate",
            param_hint="DATASET",
        )
    c = ui.console()
    chunks = to_chunks(load_documents(dataset))
    gates = SuppressionList(suppression).gates()
    if gates:
        s = screen(chunks, gates)
        chunks = s.index
        c.print(
            f"Suppression list ({len(gates)} erased): {len(s.blocked)} blocked, "
            f"{len(s.redacted)} redacted, {len(s.review)} for review"
        )
        for chunk_id in s.review:
            c.print(
                f"  review  {chunk_id}  (a name of an erased person, no strong identifier)",
                markup=False,
            )
    store = QdrantStore.connect(qdrant_url)
    with ui.working(c, f"Embedding {len(chunks)} chunks..."):
        index_chunks(store, SentenceTransformerEmbedder(), chunks)
    c.print(f"[green]Indexed {store.count()} chunks[/] into {escape(store.location)}")


@app.command(
    epilog=(
        'Examples:\n\n  erasure-proof ask "Why was Fred Hernandez charged twice?"\n\n'
        '  erasure-proof ask "..." --no-answer   (retrieval only, no Ollama)'
    ),
)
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
    model: Model = DEFAULT_MODEL,
    ollama_url: OllamaUrl = DEFAULT_OLLAMA_URL,
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    cache_collection: CacheCollection = DEFAULT_CACHE,
) -> None:
    """Answer a question the way the RAG pipeline would, and show the chunks it used.

    Like a real deployment, this leaves copies behind: the question goes into the query log,
    and the answer into the semantic cache together with the chunk IDs it was built from.
    """
    c = ui.console()
    if log:
        QueryLogStore(query_log).append(question, user_id)

    with ui.working(c, "Loading the embedding model..."):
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
            c.print(
                f"[cyan]Cache hit[/] ({escape(cached.chunk_id)}), "
                f"built from {escape(str(cached.metadata['derived_from']))}"
            )
            c.print(cached.text, markup=False)
            return

    hits = store.search(vector, k)
    for rank, (chunk, score) in enumerate(hits, 1):
        c.print(
            f"\n[bold]\\[{rank}][/]  score={score:.3f}  {escape(chunk.doc_id)}  "
            f"[dim]owner={escape(str(chunk.owner_id))}[/]"
        )
        c.print(chunk.text, markup=False)
    if answer:
        generator = OllamaGenerator(model=model, url=ollama_url)
        try:
            with ui.working(c, f"Asking {model}..."):
                text = generator.answer(question, [chunk for chunk, _ in hits])
        except RuntimeError as e:
            raise typer.BadParameter(str(e), param_hint="--ollama-url") from e
        c.print(f"\n[bold]Answer[/] ({escape(model)}):")
        c.print(text, markup=False)
        if semantic_cache is not None:
            semantic_cache.ensure(len(vector))
            semantic_cache.put(
                f"c-{uuid.uuid4().hex[:12]}",
                question,
                vector,
                text,
                [ch.chunk_id for ch, _ in hits],
            )


@app.command(
    "find",
    epilog=(
        "Examples:\n\n"
        "  erasure-proof find --first-name Fred --last-name Hernandez "
        "--email fred.hernandez@example.net\n\n"
        "  erasure-proof find --customer-id P01 --sources data/dataset/docs --json"
    ),
)
def find_cmd(
    first_name: FirstName = None,
    last_name: LastName = None,
    email: Emails = None,
    phone: Phones = None,
    iban: Ibans = None,
    customer_id: CustomerIds = None,
    gender: Gender = None,
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    collection: Collection = "documents",
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    sources: Sources = None,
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
    _print_hits(ui.console(), hits, [s.location for s in stores], show_matches)


@app.command(
    "erase",
    epilog=(
        "Examples:\n\n"
        "  erasure-proof erase --first-name Fred --last-name Hernandez "
        "--email fred.hernandez@example.net   (dry run: shows the plan)\n\n"
        "  erasure-proof erase ... --apply --ticket DSR-2026-0042   (asks before erasing)\n\n"
        "  erasure-proof erase ... --apply --ticket DSR-2026-0042 --yes   (scripts: no question)"
    ),
)
def erase_cmd(
    first_name: FirstName = None,
    last_name: LastName = None,
    email: Emails = None,
    phone: Phones = None,
    iban: Ibans = None,
    customer_id: CustomerIds = None,
    gender: Gender = None,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help="Actually erase. Without it, only the plan is shown.",
            rich_help_panel=ERASE,
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Don't ask before erasing. Only a terminal is ever asked (DECISIONS.md 020).",
            rich_help_panel=ERASE,
        ),
    ] = False,
    answers: Annotated[
        bool,
        typer.Option(
            help="Also check generated answers in the retrieval probe (Ollama).",
            rich_help_panel=ERASE,
        ),
    ] = False,
    names: Annotated[
        bool,
        typer.Option(
            help="Independent names probe with spaCy (needs `uv sync --group ner`). See 012.",
            rich_help_panel=ERASE,
        ),
    ] = False,
    suppress: Annotated[
        bool,
        typer.Option(
            help="Add the person to the suppression list after erasing.", rich_help_panel=ERASE
        ),
    ] = True,
    ticket: Annotated[
        str | None,
        typer.Option(
            help="The company's request ticket ID. Required with --apply (asked for in a "
            "terminal). See 005.",
            rich_help_panel=REPORT,
        ),
    ] = None,
    report_dir: ReportDir = DEFAULT_REPORTS,
    model: Model = DEFAULT_MODEL,
    ollama_url: OllamaUrl = DEFAULT_OLLAMA_URL,
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    collection: Collection = "documents",
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    sources: Sources = None,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Erase one person: Find, then delete or redact, then Verify (DECISIONS.md 014, 015).

    A dry run by default: it prints what would be deleted, redacted or invalidated, per store.
    Pass --apply to do it. Review hits (a name with no strong identifier) are never touched.
    """
    from erasure_proof import erase as erase_mod
    from erasure_proof.pipeline import erase_person

    c = ui.console()
    profile = _profile(first_name, last_name, email, phone, iban, customer_id, gender)
    vectors, stores = _stores(qdrant_url, collection, cache_collection, query_log, sources)
    lossless = [s.location for s in stores if getattr(s, "lossless_delete", False)]

    def dry_plan():
        with ui.working(c, "Finding every trace..."):
            p = erase_mod.extend_to_documents(
                erase_mod.plan(find(profile, stores), lossless), stores
            )
            ids = [s.chunk_id for s in p.steps if s.location == vectors.location]
            return erase_mod.ask_near_copies(p, vectors.location, vectors.get_vectors(ids))

    if not apply:
        _print_plan(c, dry_plan())
        c.print("\n[bold]Dry run: nothing changed.[/] Pass --apply to erase.")
        return

    # Everything that can stop the run is checked before anything is deleted.
    if not ticket:
        if not _interactive():
            raise typer.BadParameter(
                "--apply writes a deletion report: pass --ticket", param_hint="--ticket"
            )
        ticket = typer.prompt("Request ticket ID (goes in the deletion report)").strip()
        if not ticket:
            raise typer.BadParameter("a ticket ID is needed", param_hint="--ticket")
    from erasure_proof import report

    key = report.content_key()
    generator = None
    if answers:
        generator = OllamaGenerator(model=model, url=ollama_url)
        try:
            generator.check()
        except RuntimeError as e:
            raise typer.BadParameter(str(e), param_hint="--ollama-url") from e
    recogniser = None
    if names:
        try:
            from erasure_proof.verify.names import SpacyNames

            recogniser = SpacyNames()
        except (ImportError, OSError) as e:
            raise typer.BadParameter(f"--names needs spaCy and its models: {e}") from e

    # 020: a person at a terminal sees the plan and says yes; scripts and --yes go straight on.
    if not yes and _interactive():
        _print_plan(c, dry_plan())
        if not typer.confirm(f"\nErase this now, under ticket {ticket}?", default=False):
            c.print("Cancelled: nothing changed.")
            raise typer.Exit(1)

    with ui.working(c, "Erasing and verifying..."):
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
        c.print(f"\n[bold]== Round {i}[/]")
        _print_plan(c, r.plan)
        if r.applied.stale:
            c.print(f"  {len(r.applied.stale)} records changed since Find; retried next round")
        for probe in r.verification.probes:
            c.print(
                f"  verify {escape(probe.name):<12} {ui.badge(probe.status, c, 5)} "
                f"({probe.checked} checked)"
            )
            for d in probe.details[:10]:
                c.print(f"      {d}", markup=False)
    if run.complete:
        c.print(f"\n[bold green]COMPLETE[/] after {len(run.rounds)} round(s), {run.seconds:.1f}s")
    else:
        c.print(
            f"\n[bold red]INCOMPLETE: needs a human[/] after {len(run.rounds)} round(s), "
            f"{run.seconds:.1f}s"
        )

    # Physical deletion (017): what compaction did, and what it can't reach.
    for location, status in run.physical.items():
        c.print(f"  disk      {location}: {status}", markup=False)
        for name in run.snapshots.get(location, []):
            c.print(
                f"  snapshot  {location}: {name} may predate this erasure; delete it", markup=False
            )
    if run.physical:
        c.print(
            "  The write-ahead log keeps the original writes until later writes rotate it out "
            "(wal_capacity_mb, 32 MB by default)."
        )
    if suppress:
        from erasure_proof.suppress import SuppressionList

        SuppressionList(suppression).add(profile)
        c.print(
            f"  Added to the suppression list ({escape(str(suppression))}): re-uploads are screened."
        )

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
        ui.console(err=True).print(
            f"\n[red]The erasure ran, but no deletion report was written:[/] {escape(str(e))}"
        )
        raise typer.Exit(1) from e
    path = r.write(report_dir)
    (path.with_suffix(".confirmation.txt")).write_text(report.confirmation(r), encoding="utf-8")
    c.print(f"\nDeletion report: {escape(str(path))}")
    c.print(f"Root hash: [bold]{r.root}[/]")
    c.print(
        "Send the root hash with the erasure confirmation, to the person and the DPO "
        f"(text in {escape(path.with_suffix('.confirmation.txt').name)}). The report is now closed."
    )
    if key is None:
        c.print(f"  [yellow]No content hashes[/]: set {report.CONTENT_KEY_ENV} (listed as a gap).")


@app.command(
    "verify-report",
    epilog="Example:  erasure-proof verify-report data/runtime/reports/<id>.jsonl --root <hash>",
)
def verify_report_cmd(
    path: Path,
    root: Annotated[
        str | None, typer.Option(help="The root hash that was sent out with the confirmation.")
    ] = None,
) -> None:
    """Check a deletion report's hash chain, and with --root that it is the original."""
    from erasure_proof.report import verify_report

    if not path.exists():
        raise typer.BadParameter(f"{path} does not exist", param_hint="PATH")
    c = ui.console()
    v = verify_report(path, root)
    for problem in v.problems:
        c.print(f"  [bold red]PROBLEM[/]  {escape(problem)}")
    if v.ok:
        what = (
            "and matches the root sent out" if root else "(pass --root to check it's the original)"
        )
        c.print(f"[bold green]OK[/]: {v.entries} entries, chain intact {what}. Root {v.root}")
    else:
        c.print("[bold red]FAILED[/]: do not rely on this report.")
    if v.previous_root:
        c.print(f"Follow-up of a report with root {v.previous_root}")
    raise typer.Exit(0 if v.ok else 1)


@app.command(
    "followup",
    epilog=(
        "Example:  erasure-proof followup data/runtime/reports/<id>.jsonl "
        "--event snapshot_deleted=snap-2026-11-01"
    ),
)
def followup_cmd(
    previous: Path,
    event: Annotated[
        list[str],
        typer.Option(
            help="kind=ref, e.g. snapshot_deleted=snap-2026-11-01. IDs only, no personal data."
        ),
    ],
    report_dir: ReportDir = DEFAULT_REPORTS,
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
    c = ui.console()
    c.print(f"Follow-up report: {escape(str(path))}")
    c.print(f"Root hash: [bold]{r.root}[/] (send it like the first one)")


@app.command("rotate-suppression-key")
def rotate_suppression_key(suppression: SuppressionPath = DEFAULT_SUPPRESSION) -> None:
    """Start a new suppression key version. Old versions stay: their entries can't be re-hashed."""
    from erasure_proof.suppress import SuppressionList

    try:
        version = SuppressionList(suppression).rotate_key()
    except RuntimeError as e:
        raise typer.BadParameter(str(e)) from e
    ui.console().print(
        f"New entries now use key version {version}; older versions are kept for matching."
    )


# ---- helpers ---------------------------------------------------------------------------------


def _interactive() -> bool:
    """A person at a terminal (so we may ask), not a script, a pipe or a test."""
    return sys.stdin.isatty() and sys.stdout.isatty()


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


ACTION_STYLE = {"delete": "red", "redact": "yellow", "invalidate": "magenta"}


def _print_plan(c, p) -> None:
    t = ui.table("action", "records", "store")
    for (location, action), n in sorted(p.counts().items()):
        t.add_row(f"[{ACTION_STYLE.get(action, '')}]{action}[/]", str(n), escape(location))
    review = {(h.location, h.chunk_id) for h in p.review}
    t.add_row("[cyan]review[/]", str(len(review)), "[dim](left for a human)[/]")
    c.print(t)
    for q in p.questions:
        c.print(
            f"  ask        {q.location} {q.chunk_id}: near-copy of {q.copy_of} "
            f"(score {q.score:.2f}). Redacted; delete the whole document? Kept unless you do.",
            markup=False,
        )


def _print_hits(c, hits: list[Hit], locations: list[str], show_matches: bool) -> None:
    # One line per record: its best confidence and every rule that matched in it.
    records: dict[tuple[str, str], list[Hit]] = {}
    for h in hits:
        records.setdefault((h.location, h.chunk_id), []).append(h)

    t = ui.table("searched", "high", "review")
    for location in locations:
        mine = {k: v for k, v in records.items() if k[0] == location}
        levels = Counter(_best(v) for v in mine.values())
        t.add_row(escape(location), str(levels["high"]), str(levels["review"]))
    c.print(t)
    if not records:
        c.print("\n[green]No traces found.[/]")
        return
    for level, style in (("high", "bold red"), ("review", "bold cyan")):
        rows = [(k, v) for k, v in records.items() if _best(v) == level]
        if not rows:
            continue
        c.print(f"\n[{style}]{level.upper()}[/] ({len(rows)})")
        for (location, chunk_id), hs in sorted(rows):
            rules = ", ".join(sorted({f"{h.kind}/{h.rule}" for h in hs}))
            c.print(f"  {location}  {chunk_id}  [{rules}]", markup=False)
            if show_matches:
                for h in hs:
                    if h.matched_text:
                        c.print(f"      {h.span}  {h.matched_text}", markup=False)


def _best(hits: list[Hit]) -> str:
    return "high" if any(h.confidence == "high" for h in hits) else "review"


# ---- entry point: known failures as one line, not a traceback --------------------------------

DEBUG_ENV = "ERASURE_PROOF_DEBUG"


def friendly(e: BaseException) -> str | None:
    """A one-line message for a failure the user can fix, or None for a real bug."""
    from erasure_proof.doctor import QDRANT_FIX

    chain = [e]
    while chain[-1].__cause__ or chain[-1].__context__:
        chain.append(chain[-1].__cause__ or chain[-1].__context__)
    names = {type(x).__name__ for x in chain}
    if names & {"ResponseHandlingException", "ConnectError", "ConnectTimeout"}:
        return f"Can't reach Qdrant ({chain[-1]}). {QDRANT_FIX[0].upper()}{QDRANT_FIX[1:]}"
    if isinstance(e, FileNotFoundError):
        return f"No such file: {e.filename}"
    if isinstance(e, RuntimeError):  # this codebase raises RuntimeError with a user message
        return str(e)
    return None


def main() -> None:
    """The `erasure-proof` script. Tests call `app` directly; this only adds the error lines."""
    try:
        app()
    except Exception as e:
        message = friendly(e)
        if message is None or os.environ.get(DEBUG_ENV):
            raise
        err = ui.console(err=True)
        err.print(f"[bold red]Error:[/] {escape(message)}")
        err.print(
            f"[dim]Run `erasure-proof doctor` to check the setup; {DEBUG_ENV}=1 for the traceback.[/]"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
