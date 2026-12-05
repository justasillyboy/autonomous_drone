"""Monte Carlo report: aggregate referee results/<round>-<seed>.json files. No ROS imports.

    python3 -m uav_sim.report results/ --out results/report.md

Success = all five targets hit and a landing on the helipad within 300 s. The success rate
gets a Wilson 95 % interval; scores get mean, quartiles and a histogram; failures are counted
by kind; where the mission's self-reported score was recorded, the referee's score is
compared with it (a gap means the mission believes it scored what it did not).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

MAX_SCORE = 200
INFRASTRUCTURE_FAILURES = {
    "result_missing",
    "result_invalid",
    "result_incomplete",
    "process_failure",
}


def valid_result(data: object) -> bool:
    """Minimum referee contract, also used by the smoke gate on the host (no ROS)."""
    if not isinstance(data, dict):
        return False
    numbers = (data.get("score"), data.get("elapsed_s"), data.get("balls_dropped"))
    self_score = data.get("self_reported_score")
    return (
        all(type(n) in (int, float) and math.isfinite(n) for n in numbers)
        and (self_score is None or (type(self_score) in (int, float) and math.isfinite(self_score)))
        and all(type(data.get(k)) is bool for k in ("takeoff", "finished", "landed_on_helipad"))
        and all(
            isinstance(data.get(k), list) and all(isinstance(v, str) for v in data[k])
            for k in ("targets_hit", "targets_missed", "failures")
        )
    )


def load_results(folder: Path) -> list[dict]:
    manifest = folder / "attempts.json"
    if manifest.exists():
        attempts = json.loads(manifest.read_text())
        if not isinstance(attempts, list):
            raise ValueError("attempts.json must contain a list")
    else:
        attempts = [
            {"scenario": path.stem, "returncode": 0}
            for path in sorted(folder.glob("*.json"))
            if re.fullmatch(r"(qualifier|semifinals|finals)-\d+", path.stem)
        ]
    out = []
    seen = set()
    for attempt in attempts:
        scenario = attempt["scenario"]
        if not re.fullmatch(r"(qualifier|semifinals|finals)-\d+", scenario) or scenario in seen:
            raise ValueError(f"invalid or duplicate scenario in attempts: {scenario!r}")
        seen.add(scenario)
        path = folder / f"{scenario}.json"
        failures = []
        try:
            data = json.loads(path.read_text())
            if not valid_result(data):
                raise ValueError("invalid referee result")
            if not data["finished"] and data["elapsed_s"] < 300:
                failures.append("result_incomplete")
                data["score"] = None  # an interrupted partial score is not a final match score
        except FileNotFoundError:
            failures.append("result_missing")
            data = {"score": None, "failures": []}
        except (ValueError, UnicodeError):
            failures.append("result_invalid")
            data = {"score": None, "failures": []}
        if attempt["returncode"] not in (0, 124):
            failures.append("process_failure")
        out.append(data | {"scenario": scenario, "failures": data["failures"] + failures})
    return out


def is_success(r: dict) -> bool:
    return (
        valid_result(r)
        and r["takeoff"]
        and r["finished"]
        and r["landed_on_helipad"]
        and 0 <= r["elapsed_s"] <= 300
        and r["balls_dropped"] == 5
        and set(r["targets_hit"]) == {"F1", "F2", "F3", "F4", "F5"}
        and len(r["targets_hit"]) == 5
        and not r["targets_missed"]
        and not INFRASTRUCTURE_FAILURES.intersection(r["failures"])
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(results: Sequence[dict]) -> dict:
    n = len(results)
    scores = sorted(r["score"] for r in results if r["score"] is not None)
    measured = len(scores)
    wins = sum(is_success(r) for r in results)
    gaps = [
        r["self_reported_score"] - r["score"]
        for r in results
        if r.get("self_reported_score") is not None and r["score"] is not None
    ]

    def q(f: float) -> float:
        return scores[min(measured - 1, int(f * measured))] if measured else None

    return {
        "runs": n,
        "referee_results": measured,
        "success_rate": wins / n if n else 0.0,
        "success_ci95": wilson(wins, n),
        "score_mean": sum(scores) / measured if measured else None,
        "score_quartiles": (q(0.25), q(0.5), q(0.75)),
        "score_histogram": Counter(min(s // 20 * 20, MAX_SCORE) for s in scores),
        "failures": Counter(f for r in results for f in r["failures"]),
        "self_report_gap_mean": sum(gaps) / len(gaps) if gaps else None,
        "self_report_overclaims": sum(g > 0 for g in gaps),
    }


def markdown(s: dict) -> str:
    lo, hi = s["success_ci95"]
    q1, med, q3 = s["score_quartiles"]
    lines = [
        f"# Monte Carlo report ({s['runs']} runs)",
        "",
        f"- Success (5 targets + helipad landing): **{s['success_rate']:.0%}** "
        f"(95 % CI {lo:.0%}-{hi:.0%})",
        f"- Referee results available: {s['referee_results']} / {s['runs']} attempts",
    ]
    if s["score_mean"] is None:
        lines.append("- Referee score: unavailable (no valid referee results)")
    else:
        lines.append(
            f"- Referee score (available results): mean {s['score_mean']:.1f} / {MAX_SCORE}, "
            f"quartiles {q1} / {med} / {q3}"
        )
    if s["self_report_gap_mean"] is not None:
        lines.append(
            f"- Self-reported minus referee score: mean {s['self_report_gap_mean']:+.1f}, "
            f"over-claimed in {s['self_report_overclaims']} runs"
        )
    lines += ["", "| Score bin | Runs |", "|---|---|"]
    lines += [f"| {b}-{b + 19} | {c} |" for b, c in sorted(s["score_histogram"].items())]
    lines += ["", "| Failure | Runs |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["failures"].most_common()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--check",
        choices=("direction", "mission"),
        help="check a single result JSON instead of aggregating a folder",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="fail if an attempt has missing/invalid results or a process failure",
    )
    args = parser.parse_args(argv)
    if args.check:
        try:
            result = json.loads(args.folder.read_text())
        except (OSError, ValueError) as exc:
            print(f"::error::{args.check} result unavailable: {exc}")
            return 1
        passed = (
            isinstance(result, dict) and result.get("passed") is True
            if args.check == "direction"
            else is_success(result)
        )
        print(f"::{'notice' if passed else 'error'}::{args.check} result: {result}")
        return int(not passed)
    results = load_results(args.folder)
    text = markdown(summarise(results))
    print(text)
    if args.out:
        args.out.write_text(text)
    failed = any(INFRASTRUCTURE_FAILURES.intersection(r["failures"]) for r in results)
    return int(args.require_complete and (not results or failed))


if __name__ == "__main__":
    raise SystemExit(main())
