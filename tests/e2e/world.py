"""What the end-to-end tests drive and look at."""

import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parents[2]
LAUNCHER = Path(__file__).with_name("launcher.py")
FRED = ["--email", "fred.hernandez@example.net", "--customer-id", "P01"]
EMAIL = FRED[1]
MARKER = "zebra-7731-refund"  # Fred's own document. It names nobody: only its owner tag is his.


def http(url: str, body: dict | None = None, method: str | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"}, method=method)
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with direct.open(request, timeout=30) as r:
        return json.load(r)


@dataclass
class Server:
    url: str
    storage: Path
    snapshots: Path


class World:
    """One company: its folder, its Qdrant collections, and the command.

    What is left is read from Qdrant's API and from the files themselves, never with the tool's
    own `find`: a test using that would share its blind spots.
    """

    def __init__(self, server: Server, folder: Path):
        self.server, self.folder = server, folder
        self.sources = folder / "sources"
        self.reports = folder / "data/runtime/reports"
        self.sources.mkdir()
        self.documents = [
            {"doc_id": f"d{i}", "owner_id": f"C-{i}", "text": f"Filler number {i} about parcels."}
            for i in range(120)
        ]
        self.documents += [
            {"doc_id": "own", "owner_id": "P01", "text": f"{MARKER} please"},
            {"doc_id": "note", "owner_id": "C-1", "text": f"Forwarded to {EMAIL} yesterday."},
        ]
        self.dataset = folder / "documents.jsonl"
        self.dataset.write_text(
            "".join(json.dumps(d) + "\n" for d in self.documents), encoding="utf-8"
        )
        for d in self.documents[-3:]:
            (self.sources / f"{d['doc_id']}.txt").write_text(d["text"], encoding="utf-8")

    def close(self) -> None:
        """Leave the server empty for the next test."""
        for collection in ("documents", "semantic_cache"):
            url = f"{self.server.url}/collections/{collection}"
            if http(f"{url}/exists")["result"]["exists"]:
                # Qdrant keeps a deleted collection's snapshots, and lists them for the next
                # collection with that name.
                for snapshot in http(f"{url}/snapshots")["result"]:
                    http(f"{url}/snapshots/{snapshot['name']}?wait=true", method="DELETE")
                http(url, method="DELETE")

    def command(self, *args: str) -> list[str]:
        return [sys.executable, str(LAUNCHER), *args]

    def env(self, kill: str = "", pause: str = "", url: str = "") -> dict[str, str]:
        env = os.environ | {
            "QDRANT_URL": url or self.server.url,
            "PYTHONPATH": str(ROOT),
            "PYTHONIOENCODING": "utf-8",
            "COLUMNS": "400",
            "E2E_KILL": kill,
            "E2E_PAUSE": pause,
            "NO_COLOR": "1",
        }
        # Typer colours its help when it sees GITHUB_ACTIONS; a secret would change the reports.
        for name in ("QDRANT_API_KEY", "ERASURE_PROOF_CONTENT_KEY", "GITHUB_ACTIONS"):
            env.pop(name, None)
        return env

    def run(self, *args: str, kill: str = "", url: str = "", stdin: str = ""):
        return subprocess.run(
            self.command(*args),
            check=False,
            cwd=self.folder,
            env=self.env(kill=kill, url=url),
            input=stdin,
            capture_output=True,
            encoding="utf-8",
            timeout=600 if os.environ.get("E2E_MODELS") else 120,  # a real model is slow
        )

    def start(self, *args: str, pause: str = "") -> subprocess.Popen:
        """Run a command in the background; with `pause`, return once it is waiting there."""
        p = subprocess.Popen(
            self.command(*args),
            cwd=self.folder,
            env=self.env(pause=pause),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        while pause and not (self.folder / "paused").exists():
            assert p.poll() is None, p.communicate()[0]
            time.sleep(0.05)
        return p

    def resume(self) -> None:
        (self.folder / "resume").touch()

    def ok(self, *args: str, **kwargs):
        r = self.run(*args, **kwargs)
        assert r.returncode == 0, f"exit {r.returncode}\n{r.stdout}\n{r.stderr}"
        return r

    def erase_args(self, *more: str, who=FRED, ticket: str = "T-1") -> list[str]:
        args = ["erase", *who, "--apply", "--ticket", ticket, "--sources", str(self.sources)]
        return [*args, *more]

    def erase(self, *more: str, who=FRED, ticket: str = "T-1", **kwargs):
        return self.run(*self.erase_args(*more, who=who, ticket=ticket), **kwargs)

    def fill(self) -> None:
        """All four stores hold something of Fred's."""
        self.ok("index", str(self.dataset))
        self.ok("ask", "please")  # the cached answer is built from his document
        self.ok("ask", f"what did {EMAIL} want", "--no-answer")

    # ---- what is really there

    def points(self, collection: str) -> dict[str, dict]:
        if not http(f"{self.server.url}/collections/{collection}/exists")["result"]["exists"]:
            return {}
        body = {"limit": 1000, "with_payload": True}
        found = http(f"{self.server.url}/collections/{collection}/points/scroll", body)
        return {str(p["id"]): p["payload"] for p in found["result"]["points"]}

    def state(self) -> dict:
        log = self.folder / "data/runtime/query_log.jsonl"
        return {
            "documents": self.points("documents"),
            "cache": self.points("semantic_cache"),
            "log": log.read_text(encoding="utf-8") if log.exists() else "",
            "files": {p.name: p.read_text(encoding="utf-8") for p in self.sources.iterdir()},
        }

    def owners(self) -> set[str]:
        return {p["owner_id"] for p in self.points("documents").values()}

    def left_of_fred(self) -> list[str]:
        now = self.state()
        left = [k for k, v in now.items() if EMAIL in json.dumps(v) or MARKER in json.dumps(v)]
        left += ["owner tag"] * any(p.get("owner_id") == "P01" for p in now["documents"].values())
        return left + ["cached answer"] * bool(now["cache"])

    def entries(self) -> list[dict]:
        """The newest report's lines."""
        newest = max(self.reports.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns)
        return [json.loads(line) for line in newest.read_text(encoding="utf-8").split("\n") if line]

    def deleted_points(self, collection: str) -> int:
        """Deleted points whose text is still in a segment, according to the server."""
        found = http(f"{self.server.url}/telemetry?details_level=4")["result"]
        (c,) = [c for c in found["collections"]["collections"] if c["id"] == collection]
        segments = [s for shard in c["shards"] for s in shard["local"]["segments"]]
        return sum(s["info"]["num_deleted_vectors"] for s in segments)

    def files_holding(self, text: str) -> list[str]:
        """Qdrant's segment files with these bytes. The write-ahead log is a known gap (017)."""
        out = []
        for f in (self.server.storage / "collections").rglob("*"):
            if "segments" not in f.parts:
                continue
            try:
                if f.is_file() and text.encode() in f.read_bytes():
                    out.append(str(f.relative_to(self.server.storage)))
            except FileNotFoundError:
                continue  # removed by the server while we looked
        return out
