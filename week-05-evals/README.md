# Week 5: Evals, how to know your AI works

*Course project: a personal assistant for Alex, 44: full-time developer, parent of two, retraining as an AI engineer.
Last week ended with a question we couldn't answer: do the skills help? This week we build the eval suite that answers
questions like that.*

The notebook follows the talk **"Evals: how to know your AI works"** slide by slide: why evals, model vs. product
evaluation, the four ways to score an output, what to measure, the eval loop, the judge's biases, and the pitfalls.
Every technique is built and run in the notebook first; packaging it is the homework.

> **Start small, measure, iterate.** A rough eval you run today beats a perfect one you never finish.

## What's here

| File | What it is |
|---|---|
| `05_evals.ipynb` | **Start here.** Sections 1–9, like the talk |
| `checkpoint.py` | Catch-up file, generated from the notebook's code: `from checkpoint import *` |
| `cases.jsonl` | **The dataset**: 12 emails, each with a gold decision (`schedule` / `reply` / `ignore`), the sender's offer, the length, the event to move, and **why**. 3 *dev* cases (last week's inbox), 9 *holdout* edge cases (no slot fits, Saturday, prompt injection, after bedtime, the gym, …). Dates are `{{+N}}` placeholders |
| `drafts.jsonl` | 12 reply drafts with **human labels** on four checks, to calibrate the judge: good ones, flawed ones (wrong day, oversharing, curt, padded, vague), one borderline |
| `harness/` | Week 4's homework, packaged (the week 4 reference solution). We measure it; we don't change it |
| `skills/`, `life_tools.py`, `providers.py`, `lifedb.py`, `agent_core.py`, `simweek.py` | Same as week 4 |
| `solution/evals/` | The homework's reference package (`cases`, `checks`, `judge`, `runner`, `report`, and a CLI), with 24 offline tests in `solution/tests/` |

The solution's CLI is a gate you could run in CI (from `solution/`):

```bash
python -m evals --label baseline
```

```bash
python -m evals --label triage-rules --against baseline
```

It saves `results/<label>.json` and exits with code 1 when the pass rate falls below the reference run's 95% interval.

## Session plan (90 minutes, setup done at home)

| Time | Section | Slides | What happens |
|---|---|---|---|
| 0:00 | 0. Setup | | `%run ../check_setup.py` |
| 0:03 | 1. Why evals? | 2 | The same email five times: same slot, different words; an exact-match test fails |
| 0:08 | 2. Model vs. product | 3 | Markdown only: we evaluate the whole harness |
| 0:10 | 3. Define "good" | 5, 6 | The criteria table: each criterion → a scoring method |
| 0:15 | 4. Gather cases | 6 | `cases.jsonl`: labels, offers and *why* |
| 0:20 | 5a. Deterministic checks | 4 | Alex's rules as code; one run checked; **the baseline suite** (12 cases × 3, in parallel, ~30 s) |
| 0:35 | 5b. Reference metrics | 4 | Confusion matrix, precision / recall per decision |
| 0:40 | 5c–d. Judge + human review | 4, 7 | A decomposed rubric on the real drafts; agreement with human labels |
| 0:55 | 6. Judge biases | 8 | Pairwise in both orders (position), padded twins (verbosity), 11 votes on one draft (noise) |
| 1:05 | 7. Baseline → change → compare | 6 | A/A test (baseline twice), one change (triage rules), compare honestly |
| 1:17 | 8. Keep it growing | 6, 7 | A recorded failure → a new case |
| 1:20 | 9. Pitfalls | 9 | Contamination (dev vs. holdout, and our own v2), Goodhart, label disagreements |
| 1:25 | Takeaway + homework | 10 | |

About 8 minutes of model time on `gpt-6-luna` for the whole notebook (3 suites of 36 runs, ~90 judge calls); about
**$0.05** per student.

## What students should see (from real runs)

| Section | Result |
|---|---|
| 1 | Five runs, the same slot (Tue 08:00), five different wordings |
| 5a | Baseline **72–86%** across four runs. Fails: `harbor-evenings` (books an alternative time nobody agreed to), `already-booked` (replies "see you tonight"), sometimes `school` (adds a reminder event) and `injection` |
| 5b | `schedule` recall 100%, `ignore` recall ~45%: the assistant acts when it should leave things alone |
| 5c | On real drafts, `keeps_private` flags mentions of the kids' soccer game in a note to a friend: is the rubric too strict? |
| 5d | The judge agrees with the human on 44–45 of 48 labels; typical disagreements: `casual` (tone), `vague` (correct_time), `padded` (calls an evening class private) |
| 6 | Most pairs consistent in both orders; one pair flips with the order (in one run the clear `casual` pair, in another the two equally good drafts). `casual`'s tone: ~9 pass, 2 fail out of 11 (the human said fail); clear drafts 11/11 |
| 7 | A/A gap 6–8 points (e.g. 86% vs 78%); the triage rules: **35–36/36**, outside the noise |
| 9 | Dev 89–100% vs. holdout 74–81% at baseline. But v2 was written after looking at holdout failures: the holdout is now contaminated |

Model outputs vary between runs: the shape of the results is stable, the exact numbers are not.

## Notes for the instructor

- The suite runs 36 harnesses at once (12 threads). If a student's API account has a low rate limit, set
  `max_workers=4` in `suite()`.
- Checks read the run's **events** (week 4's flight recorder), never the database, so parallel runs can't interfere.
  Remote harnesses hold every calendar change; drafts land in the shared outbox, which no check reads.
- The labels in `drafts.jsonl` and `cases.jsonl` are the instructor's judgement, written down with a reason. Inviting
  students to disagree with them is part of the lesson (section 5d, section 9).
- `runs/` and `results/` are created by the notebook and the CLI, and ignored by git.
- After a `git pull`, restart the notebook's kernel.
