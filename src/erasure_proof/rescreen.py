"""Re-apply the suppression list to a whole collection (COMPLIANCE C2).

The gate (018) screens uploads through `index`. A snapshot restored after an erasure bypasses
it and brings the erased people back. `rescreen` runs the same gate over every record already
in the collection: what the gate would block is deleted, what it would redact is redacted and
re-embedded, and name-only matches are only listed for a human.
"""

from collections.abc import Sequence

from erasure_proof.embed import Embedder
from erasure_proof.stores.qdrant import QdrantStore
from erasure_proof.suppress import Gate, Screened, screen


def rescreen(
    store: QdrantStore, embedder: Embedder, gates: Sequence[Gate], *, apply: bool
) -> Screened:
    """Screen every record in `store`. With `apply`, delete and redact as the gate says.

    The whole collection is screened in one call, so a name-only paragraph is still tied to
    its document's header (019).
    """
    found = screen(list(store.iter_chunks()), gates)
    if not apply:
        return found
    if found.blocked:
        store.delete_chunks(found.blocked)
    redacted = set(found.redacted)
    changed = [c for c in found.index if c.chunk_id in redacted]
    if changed:
        store.upsert(changed, embedder.embed([c.text for c in changed]))
    if (found.blocked or changed) and store.on_server:
        store.compact()  # 017: a delete alone leaves the bytes in the segment
    return found
