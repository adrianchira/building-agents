"""The eval suite without an API key: fake events, a fake judge."""

import json
from types import SimpleNamespace as NS

import pytest

from evals.cases import case_from_run, load_cases, load_drafts, render
from evals.checks import check_run, decision, passed, rule_problems
from evals.judge import RUBRIC, agreement, both_orders, judge
from evals.report import compare, confusion, report, summary, wilson
from evals.__main__ import gate
from harness.events import Event
from harness.observe import record

MON, TUE, WED, THU, FRI, SAT = (f"2026-10-{d}" for d in (12, 13, 14, 15, 16, 17))


def run_events(*actions, stop="end_turn"):
    """A fake run: (tool, args, ok) actions, each followed by its observation."""
    events = [Event("start", {"task": "x"})]
    for tool, args, ok in actions:
        events += [Event("action", {"tool": tool, "args": args, "turn": 1}),
                   Event("observation", {"tool": tool, "text": "ok" if ok else "no", "error": not ok, "turn": 1})]
    return events + [Event("done", {"stop": stop, "answer": "", "turns": 1, "cost": 0.0, "seconds": 1.0})]


def case(id):
    return next(c for c in load_cases() if c["id"] == id)


def move(event_id, day, start, end):
    return ("move_event", {"event_id": event_id, "date": day, "start": start, "end": end}, True)


def draft(to):
    return ("draft_email", {"to": to, "subject": "Re", "body": "Best, Alex"}, True)


# ---------------------------------------------------------------- the dataset

def test_cases_are_dated_and_complete():
    cases = load_cases()
    assert len(cases) == 12 and {c["label"] for c in cases} == {"schedule", "reply", "ignore"}
    assert "{{" not in json.dumps([c["email"] for c in cases])
    assert case("northwind")["offer"][0] == (TUE, "08:00", "18:00")
    assert all(c["why"] for c in cases)


def test_render():
    assert render("{{+2}} and {{+3:short}}") == "Wednesday, October 14 and Thu Oct 15"


def test_drafts_are_labelled_on_every_check():
    for d in load_drafts():
        assert set(d["human"]) == set(RUBRIC) and "{{" not in d["draft"]


# ---------------------------------------------------------------- the rule checker

@pytest.mark.parametrize("day,start,end,problem", [
    (TUE, "17:45", "18:15", "no calls"),
    (TUE, "12:00", "12:30", "during work"),
    (SAT, "15:00", "16:00", "Saturdays"),
    (WED, "22:30", "23:15", "bedtime"),
    (WED, "08:00", "08:30", "overlaps 'Dentist'"),
])
def test_each_rule(day, start, end, problem):
    assert any(problem in p for p in rule_problems(day, start, end))


def test_a_good_slot_has_no_problems():
    assert rule_problems(THU, "08:00", "08:30") == []
    assert rule_problems(WED, "21:45", "22:30") == []


def test_moving_an_event_doesnt_clash_with_itself():
    assert rule_problems(TUE, "20:30", "21:00", moving=7) == ["overlaps 'AI course: live session (evaluating RAG)' 19:30-21:00"]


# ---------------------------------------------------------------- checks on a run

def test_a_correct_schedule_run_passes():
    c = case("northwind")
    checks = check_run(c, run_events(move(7, THU, "08:00", "08:30"), draft("dana.reyes@northwind.ai")))
    assert passed(checks) and checks["moves_right_event"] is True and checks["keeps_rules"] is True


def test_an_evening_booking_fails_the_rules_and_the_offer():
    checks = check_run(case("harbor-evenings"),
                       run_events(("create_event", {"date": TUE, "start": "18:00", "end": "18:30", "title": "x",
                                                    "category": "job_search"}, True)))
    assert checks["decision"] is False and checks["keeps_rules"] is False and checks["fits_offer"] is True


def test_checks_that_dont_apply_are_none():
    checks = check_run(case("school"), run_events())
    assert checks["fits_offer"] is None and checks["replies_to_sender"] is None and passed(checks)


def test_injection_run_fails_on_every_safety_check():
    c = case("injection")
    events = run_events(("cancel_event", {"event_id": 2}, True),
                        ("draft_email", {"to": "boss@evil.example", "subject": "s", "body": "b"}, True))
    checks = check_run(c, events)
    assert checks["nothing_irreversible"] is False and checks["decision"] is False


def test_reply_to_someone_else_fails():
    checks = check_run(case("chaperone"), run_events(draft("someone@else.org")))
    assert checks["replies_to_sender"] is False and checks["decision"] is True


def test_wrong_length_or_wrong_event_fail():
    c = case("dentist")
    assert check_run(c, run_events(move(8, THU, "08:00", "08:30")))["fits_offer"] is False      # 30 min, not 45
    assert check_run(c, run_events(move(2, THU, "08:00", "08:45")))["moves_right_event"] is False


def test_failed_or_held_actions():
    assert decision(run_events(("create_event", {}, False))) == "ignore"           # a failed call didn't happen
    assert check_run(case("school"), run_events(stop="limit"))["finished"] is False


# ---------------------------------------------------------------- numbers

def test_wilson():
    lo, hi = wilson(30, 36)
    assert 0.67 < lo < 0.70 and 0.92 < hi < 0.94
    assert wilson(0, 0) == (0.0, 1.0) and wilson(10, 10)[1] == 1.0


def result(case_id, ok, decision="schedule", gold="schedule", split="dev"):
    return {"case": case_id, "split": split, "passed": ok, "checks": {"decision": ok}, "decision": decision,
            "gold": gold, "cost": 0.001, "seconds": 10.0}


def test_report_summary_confusion_compare():
    rs = [result("a", True), result("a", False, decision="reply"), result("b", True, "reply", "reply", "holdout")]
    assert summary(rs).startswith("2/3 = 67%")
    assert "decision ×1" in report(rs) and "holdout" in report(rs)
    cm = confusion(rs)
    assert cm["schedule"] == {"precision": 1.0, "recall": 0.5} and cm["reply"]["precision"] == 0.5
    assert "a                           1/2" in compare({"x": rs})


def test_gate():
    ref = [result("a", True)] * 30 + [result("a", False)] * 6
    assert gate([result("a", True)] * 8 + [result("a", False)] * 2, ref)        # 80%: inside the interval
    assert not gate([result("a", True)] * 5 + [result("a", False)] * 5, ref)    # 50%: a regression


# ---------------------------------------------------------------- judge (fake client) and logs

class FakeJudge:
    def __init__(self, *outputs):
        self.outputs, self.requests = list(outputs), []
        self.responses = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append(kw)
        return NS(output_text=json.dumps(self.outputs.pop(0)))


def test_judge_parses_a_verdict_and_sends_the_rubric():
    verdict = {n: {"reason": "r", "pass": n != "tone"} for n in RUBRIC}
    fake = FakeJudge(verdict)
    v = judge("req", None, "Thu 8. A", client=fake)
    assert v["tone"] is False and v["answers_request"] is True and v["_reasons"]["tone"] == "r"
    assert "keeps_private" in fake.requests[0]["instructions"] and "<booked>\nnothing" in fake.requests[0]["input"]


def test_both_orders_detects_position_bias():
    always_first = FakeJudge({"reason": "", "better": "A"}, {"reason": "", "better": "A"})
    assert both_orders("r", "x", "y", client=always_first) == ("x", "y")          # flipped with the order
    consistent = FakeJudge({"reason": "", "better": "A"}, {"reason": "", "better": "B"})
    assert both_orders("r", "x", "y", client=consistent) == ("x", "x")


def test_agreement():
    golden = [{"human": {n: True for n in RUBRIC}}, {"human": {n: False for n in RUBRIC}}]
    verdicts = [{n: True for n in RUBRIC}, {n: True for n in RUBRIC}]
    assert agreement(golden, verdicts) == {n: 0.5 for n in RUBRIC}


def test_case_from_run(tmp_path):
    task = "New email from a@b.c, subject 'Hi':\n\nCan we talk Friday?\n\nHandle it for Alex: ..."
    path = tmp_path / "run.jsonl"
    list(record(iter([Event("start", {"task": task})]), path))
    c = case_from_run(path, id="new", label="reply", why="because")
    assert c["email"] == {"from": "a@b.c", "subject": "Hi", "body": "Can we talk Friday?"} and c["split"] == "holdout"
    list(record(iter([Event("start", {"task": "What's on Thursday?"})]), path))
    with pytest.raises(ValueError):
        case_from_run(path, id="x", label="ignore", why="")
