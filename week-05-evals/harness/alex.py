"""Alex's harness: his tools, policy, instructions and modules."""

import lifedb
import life_tools

from . import WEEK_DIR
from .core import Harness
from .events import Limits
from .modules.memory import memory_module
from .modules.permissions import always, policy_by_effect
from .modules.sandbox import sqlite_sandbox
from .modules.skills import skills_module

ALL_TOOLS = {**life_tools.TOOLS, **life_tools.WRITE_TOOLS}
ALEX_POLICY = policy_by_effect(overrides={"draft_email": "allow", "remember": "allow"})
SKILLS_DIR = WEEK_DIR / "skills"
MEMORY_FILE = WEEK_DIR / "memories" / "alex.md"


def system_prompt() -> str:
    week = lifedb.week()
    return ("You are Alex's personal assistant. Alex is 44, a senior backend developer with a full-time job and "
            f"two kids, retraining as an AI engineer and job-hunting. Today is {week.today}; this week runs to "
            f"{week.label(6)}. All times are Eastern. Use the tools to check facts; never guess. "
            "Keep the final answer short.")


def fresh_week() -> None:
    lifedb.create_db()
    life_tools.reset()


def alex_harness(name: str = "alex", **overrides) -> Harness:
    """Interactive defaults: skills + memory, approvals asked, changes dry-run in the sandbox."""
    settings = dict(system=system_prompt(), name=name, modules=[skills_module(SKILLS_DIR), memory_module(MEMORY_FILE)],
                    policy=ALEX_POLICY, sandbox=sqlite_sandbox, limits=Limits())
    return Harness(ALL_TOOLS, **(settings | overrides))


def remote_harness(name: str, **overrides) -> Harness:
    """Nobody at the keyboard: every change is held for Alex."""
    return alex_harness(name, **({"modules": [skills_module(SKILLS_DIR)], "approver": always("hold")} | overrides))
