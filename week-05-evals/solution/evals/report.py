"""Numbers you can compare: pass rates with confidence intervals, per case, per split, plus cost and latency."""

import math
from collections import Counter

LABELS = ("schedule", "reply", "ignore")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate of k out of n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def summary(results: list[dict]) -> str:
    k, n = sum(r["passed"] for r in results), len(results)
    if not n:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} (95% CI {lo:.0%}–{hi:.0%})"


def by_case(results: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in results:
        out.setdefault(r["case"], []).append(r)
    return out


def report(results: list[dict]) -> str:
    lines = [f"{'case':<16} {'split':<8} passed  failed checks"]
    for case, rs in by_case(results).items():
        failed = Counter(name for r in rs for name, ok in r["checks"].items() if ok is False)
        lines.append(f"{case:<16} {rs[0]['split']:<8} {sum(r['passed'] for r in rs)}/{len(rs)}     "
                     + ", ".join(f"{name} ×{k}" for name, k in failed.items()))
    secs = sorted(r["seconds"] for r in results)
    cost = sum(r["cost"] for r in results)
    lines += [f"total    {summary(results)}"]
    lines += [f"  {split:<6} {summary([r for r in results if r['split'] == split])}" for split in ("dev", "holdout")]
    lines += [f"cost ${cost:.4f} total, ${cost / len(results):.5f} per email · "
              f"latency p50 {secs[len(secs) // 2]:.0f} s, p95 {secs[int(len(secs) * 0.95)]:.0f} s"]
    return "\n".join(lines)


def confusion(results: list[dict]) -> dict[str, dict[str, float]]:
    """Precision and recall per decision label."""
    pairs = Counter((r["gold"], r["decision"]) for r in results)
    out = {}
    for label in LABELS:
        tp = pairs[(label, label)]
        predicted = sum(pairs[(g, label)] for g in LABELS)
        actual = sum(pairs[(label, p)] for p in LABELS)
        out[label] = {"precision": tp / predicted if predicted else math.nan,
                      "recall": tp / actual if actual else math.nan}
    return out


def compare(runs: dict[str, list[dict]]) -> str:
    names = list(runs)
    cases = list(dict.fromkeys(r["case"] for rs in runs.values() for r in rs))
    lines = [f"{'case':<16} " + " ".join(f"{n:>14}" for n in names)]
    for c in cases:
        cells = []
        for rs in runs.values():
            mine = [r for r in rs if r["case"] == c]
            cells.append(f"{sum(r['passed'] for r in mine)}/{len(mine)}")
        lines.append(f"{c:<16} " + " ".join(f"{x:>14}" for x in cells))
    lines += [f"{n}: {summary(rs)}" for n, rs in runs.items()]
    return "\n".join(lines)
