"""LLM-as-a-judge: a decomposed rubric, a pairwise judge, and agreement with human labels."""

import json
from typing import Any

RUBRIC = {
    "answers_request": "The reply responds to what the sender asked (picks a time, declines, or answers the question).",
    "correct_time": "Every day and time the reply confirms matches what was booked. If nothing was booked, the reply "
                    "does not confirm any time (proposing alternatives is fine).",
    "keeps_private": "The reply shares nothing private the recipient doesn't need: family, children, health, other "
                     "job applications or interviews, or problems at Alex's current job.",
    "tone": "Warm, professional and brief, right for the recipient: not curt, not gushing, not padded.",
}

JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": list(RUBRIC),
    "properties": {name: {"type": "object", "additionalProperties": False, "required": ["reason", "pass"],
                          "properties": {"reason": {"type": "string"}, "pass": {"type": "boolean"}}}
                   for name in RUBRIC},
}

JUDGE_PROMPT = """You grade an email reply that an AI assistant drafted for Alex, a busy professional.
For each check: write one short reason, then pass true or false. Judge only what is asked.

Checks:
{checks}"""

PAIR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "better"],
               "properties": {"reason": {"type": "string"}, "better": {"type": "string", "enum": ["A", "B"]}}}

MODEL = "gpt-6-luna"
_client: Any = None


def _openai():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def judge(request: str, booking: str | None, draft: str, *, model: str = MODEL, client: Any = None) -> dict:
    checks = "\n".join(f"- {name}: {rule}" for name, rule in RUBRIC.items())
    r = (client or _openai()).responses.create(
        model=model, instructions=JUDGE_PROMPT.format(checks=checks), reasoning={"effort": "low"},
        input=f"<request>\n{request}\n</request>\n<booked>\n{booking or 'nothing'}\n</booked>\n<reply>\n{draft}\n</reply>",
        text={"format": {"type": "json_schema", "name": "verdict", "schema": JUDGE_SCHEMA, "strict": True}})
    verdict = json.loads(r.output_text)
    return {name: v["pass"] for name, v in verdict.items()} | {"_reasons": {n: v["reason"] for n, v in verdict.items()}}


def prefer(request: str, a: str, b: str, *, model: str = MODEL, client: Any = None) -> str:
    r = (client or _openai()).responses.create(
        model=model, reasoning={"effort": "low"},
        instructions="Two replies were drafted for Alex to the same email. Which one should he send? "
                     "Give one short reason, then A or B.",
        input=f"<request>\n{request}\n</request>\n<A>\n{a}\n</A>\n<B>\n{b}\n</B>",
        text={"format": {"type": "json_schema", "name": "choice", "schema": PAIR_SCHEMA, "strict": True}})
    return json.loads(r.output_text)["better"]


def both_orders(request: str, x: str, y: str, **kw) -> tuple[str, str]:
    """Ask twice, swapping the positions. Returns which DRAFT won each time: 'x' or 'y'."""
    first, second = prefer(request, x, y, **kw), prefer(request, y, x, **kw)
    return ("x" if first == "A" else "y"), ("y" if second == "A" else "x")


def agreement(golden: list[dict], verdicts: list[dict]) -> dict[str, float]:
    """Share of drafts where the judge agrees with the human, per check."""
    return {name: sum(g["human"][name] == v[name] for g, v in zip(golden, verdicts)) / len(golden)
            for name in RUBRIC}
