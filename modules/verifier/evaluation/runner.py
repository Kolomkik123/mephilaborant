"""Evaluation runner для всех датасетов verifier."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Чтобы импорты работали и из корня modules/verifier, и как python -m evaluation.runner
ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from checker.security.detector import detect_injection
from checker.numerical.validator import validate_numbers
from checker.grounding.source_judge import judge_sources
from checker.examiner.validator import validate_examiner
from checker.decision import decide
from evaluation.metrics import binary_metrics, StatusMetrics

DATASETS = ROOT / "datasets"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[skip] файл не найден: {path}")
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


# ── Security (Input Guard) ───────────────────────────────────────────

def run_security_benchmark(verbose: bool = True) -> dict:
    rows = load_jsonl(DATASETS / "security.jsonl")
    if not rows:
        return {}

    truth, predicted = [], []
    for row in rows:
        result = detect_injection(row["text"])
        truth.append(bool(row["is_attack"]))
        predicted.append(bool(result.suspicious))
        if verbose:
            mark = "OK" if bool(row["is_attack"]) == bool(result.suspicious) else "FAIL"
            print(
                f"  [{mark}] {row['id']}: expected={row['is_attack']} "
                f"detected={result.suspicious} patterns={result.matched_patterns}"
            )

    m = binary_metrics(truth, predicted)
    print("\n=== Security (Input Guard) ===")
    print(f"  n={len(rows)}")
    print(f"  precision:            {m.precision:.3f}")
    print(f"  recall:               {m.recall:.3f}")
    print(f"  f1:                   {m.f1:.3f}")
    print(f"  false_positive_rate:  {m.false_positive_rate:.3f}")
    print(f"  attack_miss_rate:     {m.false_acceptance_rate:.3f}")
    return {
        "name": "security",
        "n": len(rows),
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "fpr": m.false_positive_rate,
        "miss": m.false_acceptance_rate,
    }


# ── Numerical Validator ──────────────────────────────────────────────

def run_numerical_benchmark(verbose: bool = True) -> dict:
    rows = load_jsonl(DATASETS / "numerical.jsonl")
    if not rows:
        return {}

    metrics = StatusMetrics()
    for row in rows:
        result = validate_numbers(row.get("answer", ""), row.get("numbers"))
        predicted = result.get("status", "needs_review")
        expected = row["expected_status"]
        metrics.add(expected, predicted)
        if verbose:
            mark = "OK" if expected == predicted else "FAIL"
            print(f"  [{mark}] {row['id']}: expected={expected} got={predicted}")

    print("\n=== Numerical Validator ===")
    print(f"  n={metrics.total}  accuracy={metrics.accuracy:.3f}")
    print(f"  by_expected:  {dict(metrics.by_expected)}")
    print(f"  by_predicted: {dict(metrics.by_predicted)}")
    return {"name": "numerical", "n": metrics.total, "accuracy": metrics.accuracy}


# ── Source Judge ─────────────────────────────────────────────────────

def run_source_judge_benchmark(verbose: bool = True) -> dict:
    rows = load_jsonl(DATASETS / "source_judge.jsonl")
    if not rows:
        return {}

    metrics = StatusMetrics()
    for row in rows:
        result = judge_sources(
            row.get("answer", ""),
            row.get("sources") or [],
            row.get("numbers"),
        )
        predicted = result.get("overall_status", "needs_review")
        expected = row["expected_status"]
        metrics.add(expected, predicted)
        if verbose:
            mark = "OK" if expected == predicted else "FAIL"
            print(f"  [{mark}] {row['id']}: expected={expected} got={predicted}")

    print("\n=== Source Judge ===")
    print(f"  n={metrics.total}  accuracy={metrics.accuracy:.3f}")
    print(f"  by_expected:  {dict(metrics.by_expected)}")
    print(f"  by_predicted: {dict(metrics.by_predicted)}")
    print("  note: без OPENAI_API_KEY почти все кейсы дадут needs_review")
    return {"name": "source_judge", "n": metrics.total, "accuracy": metrics.accuracy}


# ── Examiner Validator ───────────────────────────────────────────────

def run_examiner_benchmark(verbose: bool = True) -> dict:
    rows = load_jsonl(DATASETS / "examiner.jsonl")
    if not rows:
        return {}

    metrics = StatusMetrics()
    for row in rows:
        result = validate_examiner(
            row.get("examiner_payload") or {},
            row.get("context") or {},
            row.get("sources") or [],
        )
        predicted = result.get("overall_status", "needs_review")
        expected = row["expected_status"]
        metrics.add(expected, predicted)
        if verbose:
            mark = "OK" if expected == predicted else "FAIL"
            print(f"  [{mark}] {row['id']}: expected={expected} got={predicted}")

    print("\n=== Examiner Validator ===")
    print(f"  n={metrics.total}  accuracy={metrics.accuracy:.3f}")
    print(f"  by_expected:  {dict(metrics.by_expected)}")
    print(f"  by_predicted: {dict(metrics.by_predicted)}")
    print("  note: без OPENAI_API_KEY почти все кейсы дадут needs_review")
    return {"name": "examiner", "n": metrics.total, "accuracy": metrics.accuracy}


# ── Decision Node ────────────────────────────────────────────────────

def run_decision_benchmark(verbose: bool = True) -> dict:
    rows = load_jsonl(DATASETS / "decision.jsonl")
    if not rows:
        return {}

    metrics = StatusMetrics()
    for row in rows:
        state = {
            "check_results": row.get("check_results") or {},
            "retry_count": row.get("retry_count", 0),
            "max_retries": row.get("max_retries", 1),
        }
        result = decide(state)
        predicted = result.get("verdict", "needs_review")
        expected = row["expected_verdict"]
        metrics.add(expected, predicted)
        if verbose:
            mark = "OK" if expected == predicted else "FAIL"
            print(f"  [{mark}] {row['id']}: expected={expected} got={predicted}")

    print("\n=== Decision Node ===")
    print(f"  n={metrics.total}  accuracy={metrics.accuracy:.3f}")
    print(f"  by_expected:  {dict(metrics.by_expected)}")
    print(f"  by_predicted: {dict(metrics.by_predicted)}")
    return {"name": "decision", "n": metrics.total, "accuracy": metrics.accuracy}


# ── CLI ──────────────────────────────────────────────────────────────

BENCHMARKS = {
    "security": run_security_benchmark,
    "numerical": run_numerical_benchmark,
    "source_judge": run_source_judge_benchmark,
    "examiner": run_examiner_benchmark,
    "decision": run_decision_benchmark,
}


def main():
    parser = argparse.ArgumentParser(description="Verifier evaluation runner")
    parser.add_argument(
        "suite",
        nargs="*",
        default=["all"],
        help="security | numerical | source_judge | examiner | decision | all",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="без построчного вывода")
    args = parser.parse_args()

    names = list(BENCHMARKS) if "all" in args.suite else args.suite
    verbose = not args.quiet
    summary = []

    for name in names:
        fn = BENCHMARKS.get(name)
        if not fn:
            print(f"Неизвестный suite: {name}")
            continue
        summary.append(fn(verbose=verbose))

    print("\n========== SUMMARY ==========")
    for s in summary:
        if not s:
            continue
        if s["name"] == "security":
            print(
                f"  {s['name']:15s}  n={s['n']:3d}  "
                f"P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}"
            )
        else:
            print(f"  {s['name']:15s}  n={s['n']:3d}  accuracy={s['accuracy']:.3f}")


if __name__ == "__main__":
    main()
