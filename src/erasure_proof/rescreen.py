"""Re-apply the suppression list to a whole collection (COMPLIANCE C2).

The gate (018) screens uploads through `index`. A snapshot restored after an erasure bypasses
it and brings the erased people back. `rescreen` runs the same gate over every record already
in the collection: what the gate would block is deleted, what it would redact is redacted and
re-embedded, and name-only matches are only listed for a human. Cached answers built from any of
those records go too (A14).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from erasure_proof.embed import Embedder
from erasure_proof.erase import GUARD_FLOOR, MAX_SHARE
from erasure_proof.errors import ErasureProofError
from erasure_proof.pipeline import compaction, load_model, stale_answers
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.stores.semantic_cache import SemanticCache
from erasure_proof.suppress import Gate, Screened, screen


@dataclass
class Rescreened(Screened):
    compacted: bool = True  # False: the deleted text may still be on disk
    physical: str = ""  # what compaction did, or why it didn't
    answers: list[str] = field(default_factory=list)  # cached answers to drop


def rescreen(
    store: QdrantStore,
    embedder: Embedder,
    gates: Sequence[Gate],
    *,
    apply: bool,
    max_share: float = MAX_SHARE,
    cache: SemanticCache | None = None,
) -> Rescreened:
    """Screen every record in `store`. With `apply`, delete and redact as the gate says.

    The whole collection is screened in one call, so a name-only paragraph is still tied to
    its document's header (019).
    """
    # A10: at upload a record that two entries overlap in is kept out, and its source still has it.
    # Here that would delete it, so the whole overlap is redacted instead.
    found = Rescreened(**vars(screen(list(store.iter_chunks()), gates, merge_overlaps=True)))
    if cache is not None:
        found.answers = _answers(cache, store, found, gates)
    if not apply:
        return found
    # T19: the same net as `erase --max-share` (021), per person: after a restore many erased
    # people are back at once, but one of them being most of the store is a bad entry.
    total, most = len(found.index) + len(found.blocked), max(found.per_person, default=0)
    if most > GUARD_FLOOR and most / total > max_share:
        raise ErasureProofError(
            f"refusing to rescreen: one entry of the suppression list matches {most} of {total} "
            f"records in {store.location} (limit {max_share:.0%}). Nothing was changed. Check "
            "the list; if this is right, pass --max-share 1"
        )
    redacted, anchors = set(found.redacted), set(found.anchors)
    changed = [c for c in found.index if c.chunk_id in redacted]
    changed.sort(key=lambda c: c.chunk_id in anchors)  # as in erase.apply (G1)
    if changed:
        load_model(embedder)  # G17: before the first delete, like erase (F2)
        store.check_vectors(embedder.dim)
    if cache is not None:
        cache.delete_chunks(found.answers)  # first: only the records tie them to a person (G1)
    if found.blocked:
        store.delete_chunks(found.blocked)
    store.replace_chunks(changed, embedder)
    if store.on_server:
        # 017: a delete alone leaves the bytes in the segment. G8: also when nothing was left
        # to delete, because an earlier run may have died or timed out before this point.
        done = [compaction(s) for s in (store, cache) if s is not None]
        found.compacted = all(ok for ok, _ in done)
        found.physical = "; ".join(dict.fromkeys(why for ok, why in done if ok == found.compacted))
    return found


def _answers(
    cache: SemanticCache, store: QdrantStore, found: Screened, gates: Sequence[Gate]
) -> list[str]:
    """Cached answers that name an erased person or were built from one of their records. A name
    alone is enough: an answer can always be given again (013.1)."""
    entries = list(cache.iter_chunks())
    named = screen(entries, gates)
    changed = {store.cited_id(c) for c in (*found.blocked, *found.redacted)}
    stale = {*named.blocked, *named.redacted, *named.review}
    return sorted(stale.union(stale_answers(entries, changed, store)))
