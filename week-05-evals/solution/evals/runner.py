"""Run the harness on every case, several times, in parallel; every run recorded to runs/<label>/."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import alex
from harness.doors.remote import triage_task
from harness.observe import recorded_run

from . import WEEK_DIR
from .checks import check_run, decision, passed

RUNS = WEEK_DIR / "runs"


def run_case(case: dict, label: str, n: int, *, runs_dir: Path = RUNS, make_harness=None, **overrides) -> dict:
    make = make_harness or alex.remote_harness
    h = make(f"{case['id']}-{n}", **overrides)
    events = recorded_run(h, triage_task(case["email"]), Path(runs_dir) / label / f"{case['id']}-{n}.jsonl",
                          quiet=True)
    checks = check_run(case, events)
    done = events[-1].data
    return {"case": case["id"], "split": case["split"], "n": n, "checks": checks, "passed": passed(checks),
            "decision": decision(events), "gold": case["label"], "cost": done["cost"],
            "seconds": done["seconds"], "events": events}


def suite(cases: list[dict], label: str, repeats: int = 3, *, workers: int = 12, **kw) -> list[dict]:
    """Every case `repeats` times. Same database for all: remote harnesses hold changes, never make them."""
    alex.fresh_week()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_case, c, label, n, **kw) for c in cases for n in range(1, repeats + 1)]
        return [f.result() for f in futures]
