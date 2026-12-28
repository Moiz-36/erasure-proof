"""J5 to J9: restores, keys and lifts, two processes at once, terminals, and files."""

import os
import re
import select
import subprocess
import sys
import time

import pytest

from erasure_proof.stores.query_log import _locked
from tests.e2e.world import EMAIL, FRED, http

ANNA = ["--customer-id", "C-55"]  # someone else who asks to be erased; owns d55
posix = pytest.mark.skipif(os.name != "posix", reason="needs POSIX")


def report_of(output: str) -> str:
    return re.search(r"Report: (\S+\.jsonl)", output).group(1)


# ---- J5: a snapshot from before the erasure is restored -----------------------------------------


@pytest.fixture
def restored(world):
    """Fred and Anna are erased, then a snapshot from before brings both back."""
    world.fill()
    documents = f"{world.server.url}/collections/documents"
    name = http(f"{documents}/snapshots?wait=true", {})["result"]["name"]
    for who, ticket in ((FRED, "T-1"), (ANNA, "T-2")):
        r = world.erase(who=who, ticket=ticket)
        assert r.returncode == 0, r.stdout + r.stderr
    assert name in str(world.entries())  # the report names the copy it can't reach
    location = (world.server.snapshots / "documents" / name).as_uri()
    http(f"{documents}/snapshots/recover?wait=true", {"location": location}, "PUT")
    assert {"P01", "C-55"} <= world.owners()  # control: they are really back
    return world


def test_J5_a_dry_rescreen_only_lists(restored):
    before = restored.points("documents")
    r = restored.ok("rescreen")
    assert "Would delete or redact 3 records" in r.stdout
    assert restored.points("documents") == before


def test_J5_rescreen_removes_everyone_who_came_back(restored):
    others = len(restored.points("documents")) - 2
    restored.ok("rescreen", "--apply")
    assert not {"P01", "C-55"} & restored.owners()
    assert EMAIL not in str(restored.points("documents"))
    assert len(restored.points("documents")) == others
    assert restored.deleted_points("documents") == 0


def test_J5_a_second_rescreen_finds_nothing(restored):
    restored.ok("rescreen", "--apply")
    assert "Deleted or redacted 0 records" in restored.ok("rescreen", "--apply").stdout


# ---- J6: keys, lifting a suppression, and follow-ups --------------------------------------------


@pytest.fixture
def erased(world):
    world.fill()
    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    return world


def test_J6_both_key_versions_keep_blocking(erased):
    erased.ok("rotate-suppression-key")
    assert erased.erase(who=ANNA, ticket="T-2").returncode == 0
    erased.ok("index", str(erased.dataset))
    assert not {"P01", "C-55"} & erased.owners()


def test_J6_a_lifted_person_is_indexed_again_and_nobody_else(erased):
    assert erased.erase(who=ANNA, ticket="T-2").returncode == 0
    erased.ok("lift-suppression", *FRED, "--ticket", "T-3")
    erased.ok("index", str(erased.dataset))
    assert "P01" in erased.owners() and "C-55" not in erased.owners()


def test_J6_a_lift_after_a_rotation_writes_a_valid_report(erased):
    erased.ok("rotate-suppression-key")
    r = erased.ok("lift-suppression", *FRED, "--ticket", "T-3")
    erased.ok("verify-report", report_of(r.stdout))
    assert EMAIL not in str(erased.entries())


def test_J6_a_follow_up_continues_the_first_report(erased):
    (first,) = erased.reports.glob("*.jsonl")
    root = erased.entries()[-1]["hash"]
    r = erased.ok("followup", str(first), "--event", "snapshot_deleted=snap-2026-11-01")
    second = re.search(r"Follow-up report: (\S+)", r.stdout).group(1)
    assert root in erased.ok("verify-report", second).stdout


def test_J6_a_changed_report_is_noticed(erased):
    (path,) = erased.reports.glob("*.jsonl")
    path.write_text(path.read_text(encoding="utf-8").replace("T-1", "T-9"), encoding="utf-8")
    r = erased.run("verify-report", str(path))
    assert r.returncode == 1 and "do not rely on this report" in r.stdout
    assert erased.run("followup", str(path), "--event", "a=b").returncode != 0


# ---- J7: two processes at once ------------------------------------------------------------------


def finish(*processes: subprocess.Popen) -> None:
    for p in processes:
        output, _ = p.communicate(timeout=120)
        assert p.returncode == 0, output


def test_J7_an_index_during_an_erasure_brings_nobody_back(world):
    world.fill()
    erasing = world.start(*world.erase_args(), pause="files")
    indexing = world.start("index", str(world.dataset))
    time.sleep(6)  # long enough to index, if nothing stopped it
    assert indexing.poll() is None  # it waits for the erasure
    world.resume()
    finish(erasing, indexing)
    assert world.left_of_fred() == []


def test_J7_two_erasures_at_once_both_finish(world):
    world.fill()
    first = world.start(*world.erase_args(), pause="files")
    second = world.start(*world.erase_args(who=ANNA, ticket="T-2"))
    time.sleep(6)
    assert second.poll() is None
    world.resume()
    finish(first, second)
    assert world.left_of_fred() == [] and "C-55" not in world.owners()
    world.ok("index", str(world.dataset))  # both are on the suppression list
    assert not {"P01", "C-55"} & world.owners()


def test_J7_an_answer_written_during_an_erasure_is_not_cached(world):
    world.fill()
    asking = world.start("ask", "please tell me", pause="answer")
    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    world.resume()
    finish(asking)
    assert world.left_of_fred() == []


# ---- J8: someone at a terminal ------------------------------------------------------------------


# Makes stdin the controlling terminal, so that Ctrl-C reaches the program, then becomes it.
TAKE_TERMINAL = "import os, sys; os.login_tty(0); os.execv(sys.argv[1], sys.argv[1:])"


class Terminal:
    def __init__(self, world, *args: str):
        import pty  # doesn't exist on Windows

        self.fd, inner = pty.openpty()
        self.seen = ""
        env = world.env() | {"TERM": "xterm"}
        self.process = subprocess.Popen(
            [sys.executable, "-c", TAKE_TERMINAL, *world.command(*args)],
            cwd=world.folder,
            env=env,
            stdin=inner,
            stdout=inner,
            stderr=inner,
        )
        os.close(inner)

    def _read(self, seconds: float) -> bool:
        if not select.select([self.fd], [], [], seconds)[0]:
            return True
        try:
            data = os.read(self.fd, 65536)
        except OSError:  # Linux says EIO when the program is gone
            return False
        self.seen += data.decode("utf-8", "replace")
        return bool(data)

    def wait_for(self, text: str) -> None:
        end = time.monotonic() + 60
        while text not in self.seen:
            assert self._read(0.5) or text in self.seen, self.seen
            assert time.monotonic() < end, self.seen

    def answer(self, prompt: str, keys: str) -> None:
        self.wait_for(prompt)
        self.seen = self.seen.split(prompt, 1)[1]
        os.write(self.fd, keys.encode())

    def end(self) -> int:
        while self._read(0.5) and self.process.poll() is None:
            pass
        os.close(self.fd)
        return self.process.wait(60)


QUESTION = "Erase this now, under ticket T-1?"


@posix
@pytest.mark.parametrize("keys", ["n\n", "\n", "\x03"], ids=["no", "enter", "ctrl-c"])
def test_J8_anything_but_yes_changes_nothing(world, keys):
    world.fill()
    before = world.state()
    t = Terminal(world, *world.erase_args())
    t.answer(QUESTION, keys)
    assert t.end() != 0
    assert "Traceback" not in t.seen
    assert world.state() == before and not list(world.reports.glob("*"))


@posix
def test_J8_the_tool_asks_who_and_then_erases_after_a_yes(world):
    world.fill()
    t = Terminal(world, *world.erase_args(who=[]))
    typed = {"first name": "", "last name": "", "emails": EMAIL, "phones": "", "ibans": ""}
    for prompt, value in (typed | {"customer ids": "P01"}).items():
        t.answer(prompt, value + "\n")
    t.answer(QUESTION, "y\n")
    assert t.end() == 0, t.seen
    assert world.left_of_fred() == []


# ---- J9: files as they are in real folders ------------------------------------------------------


def test_J9_windows_line_endings_survive_a_redaction(world):
    note = world.sources / "note.txt"
    note.write_bytes(f"Dear team,\r\nask {EMAIL}\r\nBye\r\n".encode())
    world.fill()
    assert world.erase().returncode == 0
    assert note.read_bytes() == b"Dear team,\r\nask [EMAIL]\r\nBye\r\n"


def test_J9_a_file_name_that_looks_like_markup_is_handled(world):
    odd = world.sources / "Größe [bold]100% & co.txt"
    odd.write_text(f"call {EMAIL}", encoding="utf-8")
    world.fill()
    assert odd.name in world.ok("find", *FRED, "--sources", str(world.sources)).stdout
    assert world.erase().returncode == 0
    assert odd.read_text(encoding="utf-8") == "call [EMAIL]"


def test_J9_a_log_in_use_stops_the_run_before_it_changes_anything(world):
    world.fill()
    before = world.state()
    with _locked(world.folder / "data/runtime/query_log.jsonl"):
        r = world.erase()
        assert r.returncode in (1, 2) and "Traceback" not in r.stderr
    assert world.state() == before


@posix
def test_J9_a_folder_that_cannot_be_opened_makes_the_run_incomplete(world):
    world.fill()
    secret = world.sources / "private"
    secret.mkdir()
    (secret / "x.txt").write_text(EMAIL, encoding="utf-8")
    secret.chmod(0)
    try:
        r = world.erase()
    finally:
        secret.chmod(0o700)
    assert "private" in r.stdout and not list(world.reports.glob("*.confirmation.txt"))
    assert world.erase().returncode == 0  # readable now: the same ticket can be finished
    assert (secret / "x.txt").read_text(encoding="utf-8") == "[EMAIL]"
    assert list(world.reports.glob("*.confirmation.txt"))


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux allows such a name")
def test_J9_a_file_name_that_is_not_utf8_is_erased_and_reported(world):
    world.fill()
    odd = os.path.join(os.fsencode(world.sources), b"caf\xe9.txt")
    with open(odd, "wb") as f:
        f.write(EMAIL.encode())
    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    with open(odd, "rb") as f:
        assert f.read() == b"[EMAIL]"
    (path,) = world.reports.glob("*.jsonl")
    world.ok("verify-report", str(path))


@posix
def test_J9_private_files_stay_private(world):
    world.fill()
    log = world.folder / "data/runtime/query_log.jsonl"
    log.chmod(0o600)
    assert world.erase().returncode == 0
    modes = {p.name: p.stat().st_mode & 0o077 for p in log.parent.iterdir() if p.is_file()}
    assert {n: m for n, m in modes.items() if m and not n.endswith(".lock")} == {}
