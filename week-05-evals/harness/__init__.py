"""Alex's agent harness: last week's homework, packaged (the week 4 reference solution).
This week we don't change it: we measure it.

    events.py        Event, Limits, step_cost
    core.py          Harness (run + act), Held
    context.py       desk_tokens, step_starts, SummaryTail
    modules/         permissions, sandbox, skills, memory
    doors/           interactive (SteeringQueue, chat), remote (triage + CLI), webhook
    observe.py       show, turn_table, record, replay, calls
    alex.py          Alex's setup: tools, policy, system prompt, harness factories

The harness uses the week's shared modules (providers.py, lifedb.py, life_tools.py, agent_core.py)
from this week's folder.
"""
import sys
from pathlib import Path

WEEK_DIR = Path(__file__).resolve().parents[1]          # week-05-evals/
if str(WEEK_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK_DIR))

from .core import Harness, Held  # noqa: E402
from .events import Event, Limits  # noqa: E402

__all__ = ["Harness", "Held", "Event", "Limits"]
