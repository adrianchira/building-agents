"""Alex's eval suite, packaged (week 5 homework, reference solution).

    cases.py      render, load_cases, case_from_run
    checks.py     rule_problems, bookings, drafts, decision, check_run, passed
    judge.py      RUBRIC, judge, prefer, both_orders, agreement
    runner.py     run_case, suite
    report.py     wilson, summary, report, confusion, compare (plain text)
    __main__.py   python -m evals --label v2 --repeats 3 --against baseline

It evaluates the harness in week-05-evals/harness/ and uses the week's cases.jsonl and drafts.jsonl.
"""
import sys
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[2]          # week-05-evals/
if str(WEEK_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK_DIR))
