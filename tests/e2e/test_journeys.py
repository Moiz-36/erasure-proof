"""The journeys of the end-to-end plan that matter most: J1 to J4."""

import json
import sys
import time

import pytest

from tests.e2e.launcher import KILLED
from tests.e2e.world import EMAIL, FRED, MARKER

# ---- J1: a whole request ------------------------------------------------------------------------


def test_J1_a_person_is_erased_everywhere_and_stays_gone(world):
    world.fill()
    assert {"documents", "log", "files", "cached answer"} <= set(world.left_of_fred())  # control
    others = len(world.points("documents")) - 1

    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.left_of_fred() == []
    assert len(world.points("documents")) == others  # nobody else lost a record

    (path,) = world.reports.glob("*.jsonl")
    root = world.entries()[-1]["hash"]
    world.ok("verify-report", str(path), "--root", root)
    text = path.read_text(encoding="utf-8")
    assert EMAIL not in text and MARKER not in text

    world.ok("index", str(world.dataset))  # the original files come round again
    assert "documents" not in world.left_of_fred() and "owner tag" not in world.left_of_fred()


def test_J1_identifiers_can_stay_off_the_command_line(world):
    world.fill()
    request = json.dumps({"emails": [EMAIL], "customer_ids": ["P01"]})
    r = world.erase("--person", "-", who=[], stdin=request)
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.left_of_fred() == []


# ---- J2: stops that change nothing --------------------------------------------------------------


@pytest.fixture
def filled(world):
    world.fill()
    before = world.state()
    yield world
    assert world.state() == before


def test_J2_a_dry_run_changes_nothing(filled):
    r = filled.ok("erase", *FRED, "--sources", str(filled.sources))
    assert "delete" in r.stdout and not filled.reports.exists()


def test_J2_an_identifier_that_matches_nobody_changes_nothing(filled):
    r = filled.erase(who=["--email", "fred.hernandes@example.net"])
    assert "Traceback" not in r.stderr
    assert not list(filled.reports.glob("*.confirmation.txt"))


def test_J2_without_qdrant_nothing_is_changed(filled):
    r = filled.erase(url="http://127.0.0.1:9")
    assert r.returncode == 1 and "Traceback" not in r.stderr


def test_J2_without_a_place_for_the_report_nothing_is_changed(filled):
    blocked = filled.folder / "a-file"
    blocked.write_text("", encoding="utf-8")
    r = filled.erase("--report-dir", str(blocked))
    assert r.returncode in (1, 2) and "Traceback" not in r.stderr


# ---- J3: killed on the way, then run again ------------------------------------------------------

KILLS = [f"{when}:{store}" for store in ("cache", "log", "files", "documents")
         for when in ("before", "after")]  # fmt: skip


@pytest.mark.parametrize("kill", [*KILLS, "before:compact", "before:report"])
def test_J3_a_killed_run_is_finished_by_running_it_again(world, kill):
    world.fill()
    assert world.erase(kill=kill).returncode == KILLED
    assert list(world.reports.glob("*.inprogress")) and not list(world.reports.glob("*.jsonl"))

    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.left_of_fred() == []
    assert not list(world.reports.glob("*.inprogress"))
    assert [world.deleted_points(c) for c in ("documents", "semantic_cache")] == [0, 0]


def test_J3_a_killed_run_cannot_be_finished_for_someone_else(world):
    world.fill()
    world.erase(kill="after:files")
    r = world.erase(who=["--email", "someone.else@example.net"])
    assert r.returncode != 0 and not list(world.reports.glob("*.confirmation.txt"))


# ---- J4: the bytes are gone from the disk -------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32", reason="Qdrant for Windows can't remove old segment files"
)
def test_J4_no_segment_file_holds_the_erased_text(world):
    world.fill()
    time.sleep(6)  # Qdrant writes to disk every 5 s
    assert world.files_holding(MARKER) and world.files_holding(EMAIL)  # control

    r = world.erase()
    assert r.returncode == 0, r.stdout + r.stderr
    physical = [e["data"]["what"] for e in world.entries() if e["data"].get("kind") == "physical"]
    assert physical and set(physical) == {"compacted"}
    for _ in range(20):  # the old files go with the next write to disk
        if not (left := world.files_holding(MARKER) + world.files_holding(EMAIL)):
            break
        time.sleep(1)
    assert left == []
