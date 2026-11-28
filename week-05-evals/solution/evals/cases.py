"""The dataset: emails with gold labels, dated to the simulated week."""

import json
import re
from pathlib import Path

import lifedb
import simweek
from harness.observe import replay

from . import WEEK_DIR

CASES_FILE, DRAFTS_FILE = WEEK_DIR / "cases.jsonl", WEEK_DIR / "drafts.jsonl"


def render(text: str) -> str:
    """{{+2}} -> 'Wednesday, October 28', {{+2:short}} -> 'Wed Oct 28', for the simulated week."""
    week = lifedb.week()
    return simweek._PLACEHOLDER.sub(lambda m: week.label(int(m.group(1)), short=bool(m.group(2))), text)


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    week, cases = lifedb.week(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        c["email"] = {k: render(v) for k, v in c["email"].items()}
        c["offer"] = [(week.day(d), start, end) for d, start, end in (c["offer"] or [])]
        cases.append(c)
    return cases


def load_drafts(path: Path = DRAFTS_FILE) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        out.append({**d, "request": render(d["request"]), "draft": render(d["draft"]),
                    "booking": render(d["booking"]) if d["booking"] else None})
    return out


def case_from_run(path: Path, *, id: str, label: str, why: str, offer=None, duration=None, move=None) -> dict:
    """A recorded run -> a new eval case (you write down what SHOULD have happened)."""
    task = replay(path)[0].data["task"]
    m = re.search(r"New email from (\S+), subject '(.*?)':\n\n(.*?)\n\nHandle it", task, re.S)
    if not m:
        raise ValueError("Not an inbox run: no email in the task")
    sender, subject, body = m.groups()
    return {"id": id, "split": "holdout", "email": {"from": sender, "subject": subject, "body": body},
            "label": label, "offer": offer, "duration": duration, "move": move, "why": why}
