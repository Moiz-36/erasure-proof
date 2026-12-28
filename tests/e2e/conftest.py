"""End-to-end: the real command, as its own process, against a real Qdrant server.

E2E_QDRANT is the path of a Qdrant program; without it these tests are skipped. Every test
session starts its own server on a free port with an empty temporary folder, so `index`, which
replaces a whole collection, can never reach a Qdrant that holds something.
"""

import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

from tests.e2e.world import Server, World, http


def pytest_collection_modifyitems(items):
    if not os.environ.get("E2E_QDRANT"):
        skip = pytest.mark.skip(reason="set E2E_QDRANT to a Qdrant program (see README)")
        for item in items:
            if Path(__file__).parent in item.path.parents:
                item.add_marker(skip)


def pytest_terminal_summary(terminalreporter):
    """On GitHub, show each failure as an annotation: the log itself can't be read without an
    account."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    for r in terminalreporter.getreports("failed") + terminalreporter.getreports("error"):
        text = r.longreprtext[-3000:]
        for char, code in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
            text = text.replace(char, code)
        terminalreporter.write_line(f"::error title={r.nodeid.split('::')[-1]}::{text}")


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    home = tmp_path_factory.mktemp("qdrant")
    ports = []
    for _ in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
    env = os.environ | {
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(ports[0]),
        "QDRANT__SERVICE__GRPC_PORT": str(ports[1]),
        "QDRANT__STORAGE__STORAGE_PATH": str(home / "storage"),
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(home / "snapshots"),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    with (home / "qdrant.log").open("wb") as log:
        process = subprocess.Popen(
            [os.environ["E2E_QDRANT"]], cwd=home, env=env, stdout=log, stderr=log
        )
        try:
            url = f"http://127.0.0.1:{ports[0]}"
            for _ in range(100):
                try:
                    http(url)
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"Qdrant didn't start: {(home / 'qdrant.log').read_text()[-2000:]}")
            yield Server(url, home / "storage", home / "snapshots")
        finally:
            process.kill()
            process.wait()


@pytest.fixture
def world(server, tmp_path):
    w = World(server, tmp_path)
    yield w
    w.close()
