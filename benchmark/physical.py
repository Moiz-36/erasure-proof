"""Does Qdrant's delete physically remove the data, and when? (open question, Phase 3)

A delete in most databases first only *marks* a record as gone. The bytes stay on disk until
something rewrites the file. For GDPR that matters: a disk image, a backup or a snapshot taken
afterwards would still hold the person.

The experiment, against a real Qdrant server whose storage is mounted on the host
(docker-compose.yml mounts it at data/qdrant):

  1. Fill a fresh collection with filler points plus one canary point. The canary's text is a
     random string and its vector is random, so their bytes occur nowhere else.
  2. Positive control: wait for a flush and check the canary bytes ARE on disk. If they aren't
     (compression, a different format), a later "not found" would prove nothing, so we stop.
  3. Take a snapshot, then delete the canary point.
  4. Search every file of the collection again: right after the delete, after a flush, after
     the tool's `QdrantStore.compact()`, and after enough later writes to rotate the WAL.
  5. Check the snapshot taken before the delete.

What it reports per stage: which files still contain the canary text and the canary vector.
Never personal data: the canary is random.
"""

from __future__ import annotations

import io
import random
import struct
import tarfile
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import QdrantClient, models

from erasure_proof.stores.qdrant import QdrantStore

COLLECTION = "physical_probe"
DIM = 384
FILLER = 2000


@dataclass
class Scan:
    stage: str
    found: dict[str, list[str]] = field(default_factory=dict)  # needle -> files holding it
    files: int = 0

    @property
    def clean(self) -> bool:
        return not any(self.found.values())

    def _hit(self, name: str, data: bytes, needles: dict[str, bytes]) -> None:
        self.files += 1
        for key, needle in needles.items():
            if needle in data:
                self.found.setdefault(key, []).append(name)


def _vector(rng: random.Random) -> list[float]:
    return [rng.uniform(-1, 1) for _ in range(DIM)]


def scan_dir(root: Path, needles: dict[str, bytes], stage: str) -> Scan:
    """Search every file under `root` for each needle's bytes."""
    s = Scan(stage)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        s.files += 1
        try:
            data = path.read_bytes()
        except OSError:
            continue  # a file being rewritten right now
        s._hit(path.relative_to(root).as_posix(), data, needles)
    return s


def scan_tar(blob: bytes, needles: dict[str, bytes], stage: str) -> Scan:
    """Search a snapshot archive, including archives nested inside it (segments are tars)."""
    s = Scan(stage)

    def walk(data: bytes, prefix: str) -> None:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                content = tar.extractfile(member).read()
                name = f"{prefix}{member.name}"
                s._hit(name, content, needles)
                if member.name.endswith(".tar"):
                    walk(content, f"{name}/")

    walk(blob, "")
    return s


def run(
    url: str, storage: Path, flush_wait: float = 8.0, seed: int = 11, wal_batches: int = 120
) -> list[Scan]:
    """Run the experiment. `storage` is the host path of Qdrant's /qdrant/storage."""
    rng = random.Random(seed)
    client = QdrantClient(url=url, timeout=300)  # snapshots on a Windows bind mount are slow
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE)
    )

    canary_text = f"canary-{uuid.UUID(int=rng.getrandbits(128)).hex}"
    canary_vec = _vector(rng)
    points = [
        models.PointStruct(id=i, vector=_vector(rng), payload={"text": f"filler document {i}"})
        for i in range(1, FILLER + 1)
    ]
    canary_id = FILLER + 1
    points.append(
        models.PointStruct(id=canary_id, vector=canary_vec, payload={"text": canary_text})
    )
    for i in range(0, len(points), 500):
        client.upsert(COLLECTION, points[i : i + 500], wait=True)

    # Qdrant normalises cosine vectors in float32 before storing them, so read back the exact
    # stored values instead of normalising here (float64 rounding would give other bytes).
    stored = client.retrieve(COLLECTION, [canary_id], with_vectors=True)[0].vector
    needles = {
        "text": canary_text.encode(),
        "vector (stored)": struct.pack(f"<{DIM}f", *stored)[:64],  # 16 floats: unique enough
        "vector (as sent)": struct.pack(f"<{DIM}f", *canary_vec)[:64],  # what the WAL logs
    }
    root = storage / "collections" / COLLECTION
    scans: list[Scan] = []

    time.sleep(flush_wait)
    scans.append(scan_dir(root, needles, "before delete (control)"))
    if not {"text", "vector (stored)"} <= scans[-1].found.keys():
        return scans  # the control failed: absence later would prove nothing

    snap = client.create_snapshot(COLLECTION, wait=True)
    client.delete(COLLECTION, models.PointIdsList(points=[canary_id]), wait=True)
    assert client.retrieve(COLLECTION, [canary_id]) == []  # logically gone
    scans.append(scan_dir(root, needles, "right after delete"))

    time.sleep(flush_wait)
    scans.append(scan_dir(root, needles, "after flush"))

    # The tool's own step: force the vacuum optimizer to rewrite the segment. The defaults
    # (20% deleted, at least 1000 vectors) never fire for one deleted point.
    assert QdrantStore(client, COLLECTION).compact()
    time.sleep(flush_wait)
    scans.append(scan_dir(root, needles, "after compact()"))

    # The WAL keeps every update request until its segment file is rotated out. Overwrite the
    # filler points again and again (the collection doesn't grow) until the canary is gone.
    last = scans[-1]
    for batch in range(1, wal_batches + 1):
        refill = [
            models.PointStruct(id=i, vector=_vector(rng), payload={"text": f"filler document {i}"})
            for i in range(1, 501)
        ]
        client.upsert(COLLECTION, refill, wait=True)
        if batch % 10 == 0:
            time.sleep(flush_wait)
            last = scan_dir(root, needles, f"after {batch} x 500 overwrites")
            if last.clean:
                break
    scans.append(last)

    with urllib.request.urlopen(f"{url}/collections/{COLLECTION}/snapshots/{snap.name}") as r:
        scans.append(scan_tar(r.read(), needles, "snapshot taken before delete"))
    client.delete_snapshot(COLLECTION, snap.name, wait=True)
    client.delete_collection(COLLECTION)
    return scans
