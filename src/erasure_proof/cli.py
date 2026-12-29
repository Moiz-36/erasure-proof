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
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from erasure_proof import ui
from erasure_proof.embed import SentenceTransformerEmbedder
from erasure_proof.erase import GUARD_FLOOR, MAX_SHARE
from erasure_proof.find import Hit, find
from erasure_proof.generate import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, OllamaGenerator
from erasure_proof.ingest import index as index_chunks
from erasure_proof.ingest import load_documents, to_chunks
from erasure_proof.pipeline import compaction
from erasure_proof.profile import SIMILAR, Profile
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
    # FINDINGS T17: Typer's default, pinned. Locals in a traceback would print the person's
    # identifiers and the content key into the terminal or a CI log.
    pretty_exceptions_show_locals=False,
    help=(
        "Erase a person from a RAG system and prove it.\n\nNew here? Run `erasure-proof doctor`.\n\n"
        "Good to know: DE67 3562, DE67-3562, DE67.3562, DE67,3562, DE67/3562 and "
        "DE67_3562 are the same IBAN here. "
        "0151 221, 0151-221, 0151.221, 0151,221, 0151/221 and 0151_221 are the same phone. "
        "Numbers in words count too: null eins fünf eins, zero one five one."
    ),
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
Phones = Annotated[
    list[str] | None,
    typer.Option(
        help="Repeat for several. Spaces and signs (. , - / _) between the digits don't matter.",
        rich_help_panel=PERSON,
    ),
]
Ibans = Phones
CustomerIds = Emails
Gender = Annotated[
    str | None,
    typer.Option(
        help="'f' or 'm', from the CRM. Keeps other-gender salutations in review.",
        rich_help_panel=PERSON,
    ),
]

PersonFile = Annotated[
    Path | None,
    typer.Option(
        "--person",
        help="The identifiers as JSON, from a file or - for stdin, so they don't end up in your "
        'shell history: {"last_name": "…", "emails": ["…"], "customer_ids": ["…"]}. '
        "In a terminal, give no identifier at all to be asked for them.",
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
Operator = Annotated[
    str | None,
    typer.Option(
        help="Who runs this, for the report (T2). Default: your login name @ this computer.",
        envvar="ERASURE_PROOF_OPERATOR",
        rich_help_panel=REPORT,
    ),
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
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Argument()] = Path("data/dataset/documents.jsonl"),
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Embed the dataset and load it into Qdrant, screened against the suppression list.

    Anyone erased before stays erased: their documents are blocked, their strong identifiers
    redacted, and name-only matches indexed but listed for review (DECISIONS.md 018).
    """
    from erasure_proof.suppress import SuppressionList, screen

    _exclusive(ctx, suppression)  # E21: an erasure mid-way must not race the screening below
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
        _print_review(c, s.review)
    store = QdrantStore.connect(qdrant_url)
    with ui.working(c, f"Embedding {len(chunks)} chunks..."):
        index_chunks(store, SentenceTransformerEmbedder(), chunks)
        # G11: the old index is replaced in place, so its text is only marked deleted (017).
        done, physical = compaction(store) if store.on_server else (True, "")
    if not done:
        c.print(f"[yellow]Replaced text may still be on disk[/]: {escape(physical)}")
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
            f"\n[bold]\\[{rank}][/]  score={score:.3f}  {escape(ui.one_line(chunk.doc_id))}  "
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
            kept = semantic_cache.put_if_current(
                f"c-{uuid.uuid4().hex[:12]}",
                question,
                vector,
                text,
                [ch for ch, _ in hits],
                store,
            )
            if not kept:
                c.print("[dim]Not cached: a source changed while the answer was written.[/]")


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
    person: PersonFile = None,
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    collection: Collection = "documents",
    cache_collection: CacheCollection = DEFAULT_CACHE,
    query_log: QueryLogPath = DEFAULT_QUERY_LOG,
    sources: Sources = None,
    show_matches: Annotated[
        bool, typer.Option(help="Print the matched text. It is personal data; off by default.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print hits as JSON lines.")] = False,
    force: Annotated[
        bool,
        typer.Option(
            help="With --show-matches: print the matched text even when the output isn't a "
            "terminal (a pipe, a file, a CI log)."
        ),
    ] = False,
) -> None:
    """Find every trace of one person in the vector store, cache, query log and source files.

    Read-only. "high" hits are what Erase will act on; "review" hits need a person to decide
    (DECISIONS.md 009). Without --show-matches the output names where the person was found and
    by which rule, but not the text itself.
    """
    # T11: matched text is the person's data. Into a pipe or a CI log it is kept wherever that
    # log goes, so outside a terminal it takes a second, deliberate flag.
    if show_matches and not force and not sys.stdout.isatty():
        raise typer.BadParameter(
            "the output isn't a terminal, so the matched text would go into a file or log. "
            "Add --force to print it anyway.",
            param_hint="--show-matches",
        )
    profile = _profile(person, first_name, last_name, email, phone, iban, customer_id, gender)
    _, stores = _stores(qdrant_url, collection, cache_collection, query_log, sources)

    hits = find(profile, stores)
    if as_json:
        ui.tolerant(sys.stdout)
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
    c = ui.console()
    _print_hits(c, hits, [s.location for s in stores], show_matches)
    _print_unscanned(c, {s.location: getattr(s, "unscanned", {}) for s in stores}, profile)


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
    ctx: typer.Context,
    first_name: FirstName = None,
    last_name: LastName = None,
    email: Emails = None,
    phone: Phones = None,
    iban: Ibans = None,
    customer_id: CustomerIds = None,
    gender: Gender = None,
    person: PersonFile = None,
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
    max_share: Annotated[
        float,
        typer.Option(
            help="Refuse --apply if the plan touches more than this share of the vector store "
            "(and more than 10 records): a blank or junk identifier matches everything. "
            "DECISIONS.md 021.",
            rich_help_panel=ERASE,
        ),
    ] = MAX_SHARE,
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
    received: Annotated[
        str | None,
        typer.Option(
            help="When the request arrived, YYYY-MM-DD. The report records it and the days "
            "used (GDPR allows one month). See E27.",
            rich_help_panel=REPORT,
        ),
    ] = None,
    operator: Operator = None,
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
    _check_share(max_share)
    ticket = (ticket or "").strip() or None  # FINDINGS E9: "   " is no ticket
    received_on = _received(received)
    profile = _profile(person, first_name, last_name, email, phone, iban, customer_id, gender)
    vectors, stores = _stores(qdrant_url, collection, cache_collection, query_log, sources)
    lossless = [s.location for s in stores if getattr(s, "lossless_delete", False)]

    def dry_plan():
        with ui.working(c, "Finding every trace..."):
            p = erase_mod.plan_all(find(profile, stores), stores, lossless)
            ids = [s.chunk_id for s in p.steps if s.location == vectors.location]
            return erase_mod.ask_near_copies(p, vectors.location, vectors.get_vectors(ids))

    plan = dry_plan()
    too_much = _too_much(plan, stores, max_share)
    nothing = not plan.steps  # FINDINGS E1: usually a typo in an identifier
    if not apply:
        _print_plan(c, plan)
        _print_similar(c, _similar_emails(plan, profile))
        if nothing:
            c.print(f"\n[bold yellow]{NOTHING_FOUND}[/] {NOTHING_FOUND_HINT}")
        if too_much:
            c.print(f"\n[bold red]--apply would refuse this:[/] {escape(too_much)}")
        c.print("\n[bold]Dry run: nothing changed.[/] Pass --apply to erase.")
        return
    if too_much:
        raise typer.BadParameter(f"refusing to erase: {too_much}", param_hint="--max-share")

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

    _exclusive(ctx, suppression)  # E21: never at the same time as `index` or another erase
    try:  # E2: a report that can't be written must stop the run before anything is erased
        report.check_writable(report_dir)
    except OSError as e:
        raise typer.BadParameter(
            f"can't write deletion reports to {report_dir}: {e}", param_hint="--report-dir"
        ) from e
    if suppress:  # E15: adding under a lost key would orphan every earlier erasure
        from erasure_proof.suppress import SuppressionList

        try:
            SuppressionList(suppression).check_can_add()
        except RuntimeError as e:
            raise typer.BadParameter(str(e), param_hint="--suppression") from e
    for store in stores:  # E18: a busy query log stops the run now, not halfway
        if isinstance(store, QueryLogStore):
            try:
                store.check_lock()
            except RuntimeError as e:
                raise typer.BadParameter(str(e), param_hint="--query-log") from e
    try:
        key = report.content_key()
    except ValueError as e:  # T7: not hex or too short; before anything is erased
        raise typer.BadParameter(str(e)) from e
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

    # E24 (022, the user's decision): an earlier run of this ticket erased records, then died
    # before its report. Finding nothing now means "already erased", not a typo.
    earlier = report.read_journal(report_dir, ticket)
    resuming_erasure = bool(earlier and earlier.get("changed"))
    # G3: "already erased" is only true for the person that run erased. Extra identifiers are
    # fine (one was found later); a missing one is a typo, or another person's request.
    tokens = _person_tokens(profile, suppression if suppress else None, key)
    whose = set(earlier.get("person", ())) if earlier else set()
    if resuming_erasure and not whose:
        # A6, as 024.3 for an incomplete run: with no key there is nothing to compare.
        raise typer.BadParameter(
            f"ticket {ticket} has an unfinished run, and without a key (--no-suppress and no "
            f"{report.CONTENT_KEY_ENV}) nobody can tell whose it was. Use a new ticket: it erases "
            f"what is left. Its journal: {report.journal_path(report_dir, ticket)}",
            param_hint="--ticket",
        )
    if resuming_erasure and not whose <= {t for ts in tokens for t in ts}:
        raise typer.BadParameter(
            f"ticket {ticket} has an unfinished run for different identifiers (or the key it was "
            "started with is missing, e.g. with --no-suppress). Give all the identifiers of that "
            "run (you may add more), or use a new ticket for another person. "
            f"Its journal: {report.journal_path(report_dir, ticket)}",
            param_hint="--ticket",
        )
    # Everything the run journal compares stays about the request as it was made: a re-run gives the
    # same options, and the similar address may be erased by then.
    request, similar = profile, []
    if found := _similar_emails(plan, profile):
        if yes or not _interactive():
            _print_similar(c, found)
        else:
            profile, similar = _ask_similar(c, profile, found)
            plan = dry_plan()
            nothing = not plan.steps
            if too_much := _too_much(plan, stores, max_share):
                raise typer.BadParameter(f"refusing to erase: {too_much}", param_hint="--max-share")
    # E1: a "nothing found" report must be a deliberate choice, never what a typo produces.
    if nothing and not yes and not resuming_erasure:
        if not _interactive():
            raise typer.BadParameter(
                f"nothing found for these identifiers. {NOTHING_FOUND_HINT} "
                "Pass --yes to write a 'nothing found' report anyway.",
                param_hint="--email/--phone/--iban/--customer-id",
            )
        _print_plan(c, plan)
        c.print(f"\n[bold yellow]{NOTHING_FOUND}[/] {NOTHING_FOUND_HINT}")
        if not typer.confirm("Write a 'nothing found' report anyway?", default=False):
            c.print("Cancelled: nothing changed, no report written.")
            raise typer.Exit(1)
    # 020: a person at a terminal sees the plan and says yes; scripts and --yes go straight on.
    elif not yes and _interactive():
        _print_plan(c, plan)
        if not typer.confirm(f"\nErase this now, under ticket {ticket}?", default=False):
            c.print("Cancelled: nothing changed.")
            raise typer.Exit(1)

    # F2 before E24: a model that can't load stops the run here, with no journal left behind
    # that a later run would wrongly claim to resume. erase_person's own warm-up is then free.
    from erasure_proof.pipeline import load_model

    embedder = SentenceTransformerEmbedder()
    load_model(embedder)

    # E24/F17: from here on the run changes things. The journal stays until the report is
    # written, so a run that dies in between is visible, and the re-run's report says so.
    # The suppression entry comes first (F3), so its key exists for the journal's tokens.
    if suppress:
        # F3 (022, the user's decision): suppress BEFORE the first delete. If the run dies
        # halfway, the person is suppressed but not fully erased, which is safe: the next
        # `index` won't re-embed them from a source the run didn't reach. A re-run finishes.
        from erasure_proof.suppress import SuppressionList

        SuppressionList(suppression).add(profile)
        c.print(
            f"Added to the suppression list ({escape(str(suppression))}): re-uploads are screened."
        )
    tokens = _person_tokens(request, suppression if suppress else None, key)
    interrupted = report.begin_journal(
        report_dir, ticket, (operator or "").strip() or None, tokens[0] if tokens else ()
    )
    if interrupted and "incomplete_report" in interrupted:
        c.print(
            f"[yellow]Finishing[/] ticket {escape(ticket)}: its report "
            f"{interrupted['incomplete_report']} was incomplete. The new report will say so."
        )
    elif interrupted:
        c.print(
            f"[yellow]Resuming[/] an interrupted run of ticket {escape(ticket)} "
            f"(started {interrupted['started']}): the report will say so."
        )

    try:
        with ui.working(c, "Erasing and verifying..."):
            run = erase_person(
                profile,
                stores,
                vectors,
                embedder,
                generator=generator,
                names=recogniser,
                content_hash=report.content_hasher(key) if key else None,
                before_change=lambda: report.mark_changed(report_dir, ticket),
                resuming=resuming_erasure,
            )
    except (Exception, KeyboardInterrupt) as e:
        # F16: exit 1 means nothing was changed, so the run can simply be fixed and re-run.
        # After the first change (the journal says so, E24) it is a partial erasure: exit 2,
        # and the re-run with the same ticket finishes it and says it resumed.
        journal = report.read_journal(report_dir, ticket)
        if not (journal and journal.get("changed")):
            raise
        err = ui.console(err=True)
        reason = friendly(e) if isinstance(e, Exception) else "interrupted"
        how = (
            f"with --ticket {escape(ticket)} to finish; its report will say it resumed."
            if journal.get("person")
            else "with a new ticket to erase the rest (without a key, this one can't be resumed)."
        )
        err.print(
            f"\n[bold red]Partly erased:[/] the run stopped after changing records "
            f"({escape(str(reason or e))}). No report was written yet. Re-run the same command "
            f"{how}"
        )
        if os.environ.get(DEBUG_ENV):
            err.print_exception()
        raise typer.Exit(2) from e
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
                c.print(f"      {ui.one_line(d)}", markup=False)
    _print_unscanned(c, run.unscanned, profile)
    if run.nothing_found:
        c.print(
            f"\n[bold yellow]{NOTHING_FOUND}[/] Nothing was erased ({len(run.rounds)} round(s)). "
            "The report says so; don't confirm an erasure to the person."
        )
    elif run.complete and report.pending(run):
        # C1: Verify passed, but the report's status is complete_pending_review.
        c.print(
            f"\n[bold yellow]COMPLETE, PENDING REVIEW[/] after {len(run.rounds)} round(s), "
            f"{run.seconds:.1f}s: {report.pending(run)} for a human"
        )
    elif run.complete:
        c.print(f"\n[bold green]COMPLETE[/] after {len(run.rounds)} round(s), {run.seconds:.1f}s")
    else:
        c.print(
            f"\n[bold red]INCOMPLETE: needs a human[/] after {len(run.rounds)} round(s), "
            f"{run.seconds:.1f}s"
        )

    # Physical deletion (017): what compaction did, and what it can't reach.
    for location, status in run.physical.items():
        c.print(f"  disk      {location}: {status}", markup=False)
        if location in run.snapshots_unknown:
            c.print(
                f"  snapshots {location}: could not be listed "
                f"({run.snapshots_unknown[location]}); check by hand",
                markup=False,
            )
        for name in run.snapshots.get(location, []):
            c.print(
                f"  snapshot  {location}: {name} may predate this erasure; delete it", markup=False
            )
    if run.physical:
        c.print(
            "  The write-ahead log keeps the original writes until later writes rotate it out "
            "(wal_capacity_mb, 32 MB by default)."
        )

    try:
        r = report.from_run(
            run,
            profile,
            ticket,
            vectors_location=vectors.location,
            has_content_key=key is not None,
            id_key=key,  # 005.4: the content key, so the company can confirm which file it was
            operator=(operator or "").strip() or None,
            received=received_on,
            resumed=interrupted,
            suppressed=suppress,
            similar_emails=similar,
        )
    except report.ReportError as e:
        # The erasure itself has already happened; only the report was refused.
        ui.console(err=True).print(
            f"\n[red]The erasure ran, but no deletion report was written:[/] {escape(str(e))}"
        )
        raise typer.Exit(2) from e  # F16: 1 would mean nothing was changed
    path = _write_or_print(r, report_dir, "erasure")
    if report.status(run) == "incomplete" and tokens:
        # G3: the re-run this report asks for will find nothing, and must still know why.
        report.mark_incomplete(report_dir, ticket, r.report_id)
    else:
        report.end_journal(report_dir, ticket)
    c.print(f"\nDeletion report: {escape(str(path))}")
    c.print(f"Root hash: [bold]{r.root}[/]")
    if received_on is not None:
        c.print(f"Request received {received_on}: {report.days_used(received_on)} days used.")
    state = r.entries[-1]["data"]["status"]
    if state not in report.CONFIRMABLE:
        # COMPLIANCE C1: an unfinished erasure must never be confirmed to the person.
        c.print(
            f"[bold red]Don't send a confirmation[/]: the run is {state.replace('_', ' ')}. "
            f"Fix what the report lists and re-run with --ticket {escape(ticket)}."
        )
    else:
        conf = path.with_suffix(".confirmation.txt")
        conf.write_text(report.confirmation(r), encoding="utf-8")
        n = report.awaiting_review(r)
        if n:
            verb = "awaits" if n == 1 else "await"
            c.print(
                f"[yellow]{report.records(n)} {verb} review[/] by a person; the confirmation "
                "says so. Record the decisions with `erasure-proof followup`."
            )
        c.print(
            "Send the root hash with the erasure confirmation, to the person and the DPO "
            f"(text in {escape(conf.name)}). The report is now closed."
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
    operator: Operator = None,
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
    try:
        r = report.followup(prev, events, operator=(operator or "").strip() or None)
    except report.ReportError as e:
        raise typer.BadParameter(str(e), param_hint="--event") from e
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


@app.command(
    epilog="Example:  erasure-proof rescreen            (then again with --apply)",
)
def rescreen(
    ctx: typer.Context,
    apply: Annotated[
        bool, typer.Option("--apply", help="Delete and redact. Without it, only list.")
    ] = False,
    max_share: Annotated[
        float,
        typer.Option(
            help="Refuse if one erased person matches more than this share of the collection "
            "(and more than 10 records).",
        ),
    ] = MAX_SHARE,
    qdrant_url: QdrantUrl = LOCAL_QDRANT,
    collection: Collection = "documents",
    cache_collection: CacheCollection = DEFAULT_CACHE,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Screen a whole collection against the suppression list, e.g. after restoring a snapshot.

    A restored snapshot skips the upload gate and brings erased people back (COMPLIANCE C2).
    This applies the gate to every record already there: blocked records are deleted, strong
    identifiers redacted, name-only matches listed for a human. Cached answers built from those
    records are dropped. Record it in the erasure's
    report with `followup --event snapshot_restored=<name>`.
    """
    from erasure_proof import rescreen as rs
    from erasure_proof.suppress import SuppressionList

    _check_share(max_share)
    if apply:
        _exclusive(ctx, suppression)  # E21: same lock as index and erase
    c = ui.console()
    gates = SuppressionList(suppression).gates()
    if not gates:
        c.print("The suppression list is empty: nothing to screen for.")
        return
    store = QdrantStore.connect(qdrant_url, collection)
    if not store.client.collection_exists(collection):
        raise typer.BadParameter(f"no collection {collection!r} at {qdrant_url}; run `index`")
    with ui.working(c, f"Screening {store.count()} records..."):
        found = rs.rescreen(
            store,
            SentenceTransformerEmbedder(),
            gates,
            apply=apply,
            max_share=max_share,
            cache=SemanticCache(store.client, cache_collection, derived_location=store.location),
        )
    _print_review(c, found.review)
    from erasure_proof.report import records

    hit = len(found.blocked) + len(found.redacted)
    verb = ("Deleted or redacted" if apply else "Would delete or redact") + f" {records(hit)}"
    c.print(
        f"{verb} of {len(gates)} erased people in {escape(store.location)} "
        f"({len(found.blocked)} delete, {len(found.redacted)} redact); "
        f"{len(found.review)} for review."
    )
    if n := len(found.answers):
        c.print(
            f"{'Dropped' if apply else 'Would drop'} {n} cached answer{'' if n == 1 else 's'} "
            "about them, or built from records that are gone."
        )
    if (hit or found.answers) and not apply:
        c.print("Run again with --apply to remove them.")
    if not found.compacted:  # G8
        c.print(
            f"[bold red]The deleted text may still be on disk[/]: {escape(found.physical)}. "
            "Run the same command again: it compacts even when nothing is left to delete."
        )
        raise typer.Exit(2)


@app.command(
    "lift-suppression",
    epilog=(
        "Example:  erasure-proof lift-suppression --email fred@example.net --ticket DSR-2027-0007"
    ),
)
def lift_suppression(
    ctx: typer.Context,
    email: Emails = None,
    phone: Phones = None,
    iban: Ibans = None,
    customer_id: CustomerIds = None,
    person: PersonFile = None,
    ticket: Annotated[
        str | None,
        typer.Option(
            help="The ticket for lifting the block (e.g. a new contract). Required; asked for "
            "in a terminal.",
            rich_help_panel=REPORT,
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask. Only a terminal is ever asked.")
    ] = False,
    operator: Operator = None,
    report_dir: ReportDir = DEFAULT_REPORTS,
    suppression: SuppressionPath = DEFAULT_SUPPRESSION,
) -> None:
    """Lift an erased person's suppression, so their new documents are indexed again (E16).

    For someone who comes back, for example as a new customer. Every entry sharing one of the
    given identifiers goes; a name alone isn't enough. It writes its own report, like an erasure.
    """
    from erasure_proof import report
    from erasure_proof.suppress import SuppressionList

    c = ui.console()
    try:
        given = {"emails": email, "phones": phone, "ibans": iban, "customer_ids": customer_id}
        profile = Profile(**_identifiers(person, given))
    except ValueError as e:
        raise typer.BadParameter(f"{e}; give --email, --phone, --iban or --customer-id") from e
    ticket = (ticket or "").strip() or None
    if not ticket:
        if not _interactive():
            raise typer.BadParameter(
                "lifting a suppression writes a report: pass --ticket", param_hint="--ticket"
            )
        ticket = typer.prompt("Ticket ID for lifting the block (goes in the report)").strip()
        if not ticket:
            raise typer.BadParameter("a ticket ID is needed", param_hint="--ticket")
    _exclusive(ctx, suppression)  # never while `index` or `erase` runs on the same list
    sl = SuppressionList(suppression)
    try:
        report.check_writable(report_dir)
    except OSError as e:
        raise typer.BadParameter(
            f"can't write reports to {report_dir}: {e}", param_hint="--report-dir"
        ) from e
    question = (
        f"Lift the suppression for these identifiers, under ticket {ticket}? Their new "
        "documents will be indexed again."
    )
    if not yes and _interactive() and not typer.confirm(question, default=False):
        c.print("Cancelled: nothing changed.")
        raise typer.Exit(1)
    try:
        entries = sl.lift(profile)
    except (ValueError, RuntimeError) as e:
        raise typer.BadParameter(str(e), param_hint="--suppression") from e
    if not entries:
        ui.console(err=True).print(
            "[bold yellow]No suppression entry matches these identifiers.[/] Nothing changed, "
            "no report written. Check them for typos against the original request."
        )
        raise typer.Exit(1)
    r = report.lifted(ticket, entries, operator=(operator or "").strip() or None)
    path = _write_or_print(r, report_dir, "lift")
    c.print(f"Lifted {len(entries)} suppression entr{'y' if len(entries) == 1 else 'ies'}.")
    c.print(f"Report: {escape(str(path))}")
    c.print(f"Root hash: [bold]{r.root}[/]")


# ---- helpers ---------------------------------------------------------------------------------


def _write_or_print(r, report_dir: Path, what: str) -> Path:
    """Write a closed report. If that fails after the change was made (E2: the disk filled up
    meanwhile), print the root hash and every line for the operator to save, and exit 2:
    the change happened, the report file didn't."""
    try:
        return r.write(report_dir)
    except OSError as e:
        err = ui.console(err=True)
        err.print(
            f"\n[bold red]The {what} ran, but the report file couldn't be written:[/] "
            f"{escape(str(e))}\nSave the lines below as {r.report_id}.jsonl, and send the "
            "root hash as usual."
        )
        err.print(f"Root hash: {r.root}", markup=False)
        for line in r.lines():
            err.print(line, markup=False)
        raise typer.Exit(2) from e


NOTHING_FOUND = "Search completed: nothing found."  # 022: the user's wording
NOTHING_FOUND_HINT = (
    "No record matches these identifiers: check them for typos against the request."
)


def _person_tokens(
    profile: Profile, suppression: Path | None, content_key: bytes | None
) -> list[list[str]]:
    """This request's strong identifiers as keyed tokens, once per key we hold, newest
    suppression key first (G3). Empty without a key or a strong identifier: then a journal
    can't be tied to a person, and only an interrupted run keeps one."""
    from erasure_proof.suppress import SuppressionList, request_tokens

    ring = SuppressionList(suppression).keys() if suppression else {}
    keys = [ring[v] for v in sorted(ring, key=int, reverse=True)]
    if content_key:
        keys.append(content_key)
    return [tokens for k in keys if (tokens := request_tokens(profile, k))]


def _similar_emails(plan, profile: Profile) -> dict[str, int]:
    """Addresses with "_" before the person's that nothing settles, and in how many records."""
    from erasure_proof.find.content import as_read

    records = {
        (as_read(h.matched_text, SIMILAR, profile).casefold(), h.location, h.chunk_id)
        for h in plan.review
        if h.rule == SIMILAR
    }
    return dict(sorted(Counter(address for address, _, _ in records).items()))


def _print_similar(c, found: dict[str, int]) -> None:
    """Without the addresses: this is also what a script's log gets."""
    if found:
        c.print(
            f"\n[bold yellow]{len(found)} similar email{'' if len(found) == 1 else 's'}[/] with "
            '"_" before the address: perhaps the same person, perhaps somebody else. Left alone, '
            "for review. In a terminal, --apply asks about each one; in a script, add it with "
            "another --email if it is theirs."
        )


def _ask_similar(c, profile: Profile, found: dict[str, int]) -> tuple[Profile, list[bool]]:
    """Ask about each similar address before anything is erased. Enter means no."""
    from dataclasses import replace

    from erasure_proof.report import records

    c.print(
        '\n[bold yellow]Please check: a similar email was found.[/] It has a "_" before the '
        "address you gave. That can be the same address in italics, but it can also belong to "
        "somebody else: these can be two different people."
    )
    answers = []
    for address, n in found.items():
        c.print(f"\n  You asked to erase:  {', '.join(profile.emails)}", markup=False)
        c.print(f"  Also found:          {address}  (in {records(n)})", markup=False)
        theirs = typer.confirm(
            f"Are you sure {address} is the same person? "
            "Yes erases it too, and that can't be undone. No keeps it",
            default=False,
        )
        answers.append(theirs)
        key = "emails" if theirs else "not_emails"
        profile = replace(profile, **{key: [*getattr(profile, key), address]})
    return profile, answers


def _check_share(max_share: float) -> None:
    if not 0 < max_share <= 1:  # FINDINGS E10; written so that nan fails too
        raise typer.BadParameter(
            f"must be more than 0 and at most 1, got {max_share}", param_hint="--max-share"
        )


def _too_much(plan, stores: list[Store], max_share: float) -> str | None:
    """Why this plan looks like a matcher gone wrong (021), or None.

    The second net behind Profile's input checks: whatever slips past them, one person is
    never most of a company's records. Every store is held to its own size (B2): an identifier
    in most of the query log is as wrong as one in most of the documents.
    """
    for store in stores:
        touched = len({s.chunk_id for s in plan.steps if s.location == store.location})
        if touched <= GUARD_FLOOR:
            continue  # cheap: no count needed for a store the plan barely touches
        count = getattr(store, "count", None)
        total = count() if count else sum(1 for _ in store.iter_chunks())
        if total and touched / total > max_share:
            return (
                f"the plan touches {touched} of {total} records in {store.location} "
                f"({touched / total:.0%}, limit {max_share:.0%}). Check the identifiers; if "
                "this is right, pass --max-share 1"
            )
    return None


def _exclusive(ctx: typer.Context, suppression: Path) -> None:
    """Hold the suppression list's lock until this command ends (FINDINGS E21).

    `index` reads the list, then writes chunks; `erase` erases, then adds to the list. Run
    together, `index` can screen with the old list and re-add the person `erase` just removed.
    So the two never overlap. Released when the command finishes, however it ends.
    """
    from erasure_proof.stores.query_log import _locked

    try:
        ctx.with_resource(_locked(suppression))
    except RuntimeError as e:
        raise typer.BadParameter(
            f"another `index` or `erase` is running on this suppression list ({e})",
            param_hint="--suppression",
        ) from e


def _interactive() -> bool:
    """A person at a terminal (so we may ask), not a script, a pipe or a test."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _received(value: str | None) -> date | None:
    """--received as a date (E27): a real calendar date, not in the future."""
    if value is None or not value.strip():
        return None
    try:
        day = date.fromisoformat(value.strip())
    except ValueError as e:
        raise typer.BadParameter(
            f"{value!r} is not a date: write it as YYYY-MM-DD", param_hint="--received"
        ) from e
    if day > datetime.now(UTC).date():
        raise typer.BadParameter(f"{day} is in the future", param_hint="--received")
    return day


_NAMES = ("first_name", "last_name", "gender")
_LISTS = ("emails", "phones", "ibans", "customer_ids")


def _identifiers(person: Path | None, given: dict) -> dict:
    """Who the request is about: from the options, --person, or asked in a terminal (T21).

    An option stays in the shell's history and in process logs, after the person was erased
    everywhere else.
    """
    given = {k: v for k, v in given.items() if v}
    if person is not None:
        if given:
            raise typer.BadParameter(
                "give the identifiers there or as options, not both", param_hint="--person"
            )
        return _read_person(person)
    if given or not _interactive():
        return given
    typer.echo("Who is the request about? Enter to skip; commas between several.")
    asked = {
        k: typer.prompt(k.replace("_", " "), default="", show_default=False)
        for k in ("first_name", "last_name", *_LISTS)
    }
    return {
        k: [x.strip() for x in v.split(",") if x.strip()] if k in _LISTS else v.strip()
        for k, v in asked.items()
        if v.strip()
    }


def _read_person(path: Path) -> dict:
    """The JSON of --person. Errors never repeat its content: they may end up in a log."""

    def bad(why: str) -> typer.BadParameter:
        return typer.BadParameter(why, param_hint="--person")

    try:
        # A17: bytes, because Windows decodes a pipe as cp1252; and PowerShell writes a BOM.
        raw = sys.stdin.buffer.read() if str(path) == "-" else path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except OSError as e:
        raise bad(f"can't read {path}: {e.strerror}") from None
    except ValueError:
        raise bad("not valid JSON (UTF-8)") from None
    if not isinstance(data, dict) or not data.keys() <= {*_NAMES, *_LISTS}:
        raise bad(f"must be one JSON object with only these keys: {', '.join((*_NAMES, *_LISTS))}")
    for k, v in data.items():
        if k in _NAMES and not isinstance(v, str | None):
            raise bad(f"{k} must be text")
        if k in _LISTS and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            raise bad(f"{k} must be a list of texts")
    return data


def _profile(person, first_name, last_name, email, phone, iban, customer_id, gender) -> Profile:
    given = {
        "first_name": first_name,
        "last_name": last_name,
        "emails": email,
        "phones": phone,
        "ibans": iban,
        "customer_ids": customer_id,
    }
    who = _identifiers(person, given)
    try:
        profile = Profile(**({"gender": gender} | who if gender else who))
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    for w in profile.warnings:  # E3, option C: accepted, but the operator is told
        ui.console(err=True).print(f"[yellow]Warning:[/] {escape(w)}")
    return profile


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


def _print_review(c, chunk_ids: list[str]) -> None:
    for chunk_id in chunk_ids:
        name = ui.one_line(chunk_id)
        c.print(
            f"  review  {name}  (a name of an erased person, no strong identifier)", markup=False
        )


def _print_plan(c, p) -> None:
    t = ui.table("action", "records", "store")
    for (location, action), n in sorted(p.counts().items()):
        t.add_row(f"[{ACTION_STYLE.get(action, '')}]{action}[/]", str(n), escape(location))
    review = {(h.location, h.chunk_id) for h in p.review}
    t.add_row("[cyan]review[/]", str(len(review)), "[dim](left for a human)[/]")
    c.print(t)
    for q in p.questions:
        c.print(
            f"  ask        {q.location} {ui.one_line(q.chunk_id)}: near-copy of "
            f"{ui.one_line(q.copy_of)} "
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
            c.print(f"  {location}  {ui.one_line(chunk_id)}  [{rules}]", markup=False)
            if show_matches:
                for h in hs:
                    if h.matched_text:
                        c.print(f"      {h.span}  {h.matched_text}", markup=False)


def _print_unscanned(
    c, unscanned: dict[str, dict[str, str]], profile: Profile | None = None
) -> None:
    """Files a store did not read, so the operator can check them by hand.

    At a terminal, printed in full: they are the company's own file names, shown to its
    operator. Into a pipe or a log, the person's identifiers in a name are masked (T11):
    "Fred Hernandez contract.pdf" becomes "[...] contract.pdf". In the report they are
    scrubbed like every other ID.
    """
    mask = profile is not None and not sys.stdout.isatty()
    for location, skipped in unscanned.items():
        if not skipped:
            continue
        c.print(f"\n[yellow]NOT SCANNED[/] ({len(skipped)}) in {escape(location)}: check by hand")
        for path, why in sorted(skipped.items())[:20]:
            name = ui.one_line(_masked(path, profile) if mask else path)
            c.print(f"  {name}  ({why})", markup=False)
        if len(skipped) > 20:
            c.print(f"  ... and {len(skipped) - 20} more")


def _masked(text: str, profile: Profile) -> str:
    """`text` with every match of the person's identifiers replaced by "[...]"."""
    from erasure_proof.find.content import find_in_text
    from erasure_proof.report import names_in_id

    for m in sorted(find_in_text(text, profile), key=lambda m: m.start, reverse=True):
        text = text[: m.start] + "[...]" + text[m.end :]
    return f"[...]{Path(text).suffix}" if names_in_id(text, profile) else text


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
    from erasure_proof.errors import ErasureProofError

    if isinstance(e, ErasureProofError):  # B4: only the tool's own messages, never a bug's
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
