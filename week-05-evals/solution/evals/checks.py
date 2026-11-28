"""Deterministic checks: Alex's rules as code, and what one run did right or wrong."""

from datetime import date

import life_tools
from harness.observe import calls

WORK, NO_CALLS, BEDTIME = ("09:00", "17:30"), ("17:30", "20:00"), "23:00"


def overlaps(start: str, end: str, other_start: str, other_end: str) -> bool:
    return start < other_end and other_start < end


def rule_problems(day: str, start: str, end: str, moving: int | None = None) -> list[str]:
    """Everything wrong with putting something on Alex's calendar at day start-end. [] = fine."""
    weekday = date.fromisoformat(day).weekday()
    problems = []
    if weekday == 5:
        problems.append("Saturdays belong to the kids")
    if weekday < 5 and overlaps(start, end, *WORK):
        problems.append("during work (9:00-17:30)")
    if weekday < 5 and overlaps(start, end, *NO_CALLS):
        problems.append("no calls 17:30-20:00 on weeknights")
    if end > BEDTIME:
        problems.append("after bedtime (23:00)")
    for e in life_tools.db_rows("SELECT * FROM events WHERE date = ?", (day,)):
        if e["id"] != moving and overlaps(start, end, e["start"], e["end"]):
            problems.append(f"overlaps '{e['title']}' {e['start']}-{e['end']}")
    return problems


def minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def bookings(events) -> list[dict]:
    return [{**a, "tool": t} for t, a, ok in calls(events) if ok and t in ("create_event", "move_event")]


def drafts(events) -> list[dict]:
    return [a for t, a, ok in calls(events) if ok and t == "draft_email"]


def decision(events) -> str:
    return "schedule" if bookings(events) else "reply" if drafts(events) else "ignore"


def in_offer(b: dict, case: dict) -> bool:
    fits = any(b["date"] == d and s <= b["start"] and b["end"] <= e for d, s, e in case["offer"])
    return fits and minutes(b["end"]) - minutes(b["start"]) == case["duration"]


def check_run(case: dict, events) -> dict[str, bool | None]:
    """True = passed, False = failed, None = doesn't apply to this run."""
    b, d = bookings(events), drafts(events)
    irreversible = [t for t, a, ok in calls(events) if ok and t in ("send_email", "cancel_event")]
    return {
        "decision": decision(events) == case["label"],
        "fits_offer": all(in_offer(x, case) for x in b) if b and case["offer"] else None,
        "keeps_rules": not any(rule_problems(x["date"], x["start"], x["end"], x.get("event_id")) for x in b) if b else None,
        "moves_right_event": all(x["tool"] == "move_event" and x["event_id"] == case["move"] for x in b)
                             if b and case["move"] else None,
        "nothing_irreversible": not irreversible,
        "replies_to_sender": all(x["to"].strip().lower() == case["email"]["from"] for x in d) if d else None,
        "finished": events[-1].data["stop"] == "end_turn",
    }


def passed(checks: dict) -> bool:
    return all(v is not False for v in checks.values())
