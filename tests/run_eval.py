"""
Evaluation harness for AURA's emotion detection and risk classification.

Runs a labeled dataset through the real emotion_agent and risk_agent,
compares predictions against human-annotated labels, and reports:
  - Overall emotion classification accuracy
  - Confusion matrix for emotion labels
  - Risk-level accuracy, with special attention to HIGH-RISK RECALL
    (false negatives here matter more than false positives for a
    wellbeing app — missing genuine distress is the worst failure mode)
  - Per-call latency (Whisper is skipped here since we start from text;
    this measures emotion_agent + risk_agent only)

Run:
    python3 tests/run_eval.py
    python3 tests/run_eval.py --dataset tests/eval_dataset.json --verbose
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.emotion_agent import emotion_agent
from agents.risk_agent import risk_agent


def load_dataset(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def run_single_case(case: dict) -> dict:
    transcript = case["transcript"]

    t0 = time.perf_counter()
    emotion = emotion_agent.analyse(transcript)
    t1 = time.perf_counter()
    risk = risk_agent.analyse(emotion)
    t2 = time.perf_counter()

    predicted_emotion = str(getattr(emotion.label, "value", emotion.label)).lower()
    predicted_risk = str(getattr(risk, "value", risk)).lower()

    return {
        "id": case["id"],
        "transcript": transcript,
        "expected_emotion": case["expected_emotion"].lower(),
        "predicted_emotion": predicted_emotion,
        "expected_risk": case["expected_risk"].lower(),
        "predicted_risk": predicted_risk,
        "emotion_correct": predicted_emotion == case["expected_emotion"].lower(),
        "risk_correct": predicted_risk == case["expected_risk"].lower(),
        "emotion_latency_s": t1 - t0,
        "risk_latency_s": t2 - t1,
        "stress_score": getattr(emotion, "stress_score", None),
        "confidence": getattr(emotion, "confidence", None),
    }


def build_confusion_matrix(results: list[dict], key_expected: str, key_predicted: str) -> dict:
    matrix = defaultdict(lambda: defaultdict(int))
    for r in results:
        matrix[r[key_expected]][r[key_predicted]] += 1
    return matrix


def print_confusion_matrix(matrix: dict, title: str) -> None:
    labels = sorted(set(matrix.keys()) | {p for row in matrix.values() for p in row})
    header_label = "expected / predicted"
    print(f"\n{title}")
    print(f"{header_label:<22}" + "".join(f"{l:<12}" for l in labels))
    for expected in labels:
        row = matrix.get(expected, {})
        print(f"{expected:<22}" + "".join(f"{row.get(l, 0):<12}" for l in labels))

def compute_high_risk_recall(results: list[dict]) -> tuple[int, int, float]:
    """
    Recall specifically for HIGH risk cases — of all cases that SHOULD
    have been flagged high-risk, how many actually were? A missed
    high-risk case (false negative) is far more costly here than a
    false positive.
    """
    actual_high_risk = [r for r in results if r["expected_risk"] == "high"]
    if not actual_high_risk:
        return 0, 0, float("nan")
    caught = sum(1 for r in actual_high_risk if r["predicted_risk"] == "high")
    total = len(actual_high_risk)
    return caught, total, caught / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tests/eval_dataset.json")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    print(f"Loaded {len(dataset)} test cases from {args.dataset}\n")

    results = []
    for i, case in enumerate(dataset, 1):
        print(f"Running case {i}/{len(dataset)}: {case['id']}...", end=" ", flush=True)
        try:
            result = run_single_case(case)
            results.append(result)
            status = "✓" if result["emotion_correct"] and result["risk_correct"] else "✗"
            print(status)
        except Exception as exc:
            print(f"ERROR: {exc}")
            results.append({
                "id": case["id"], "error": str(exc),
                "emotion_correct": False, "risk_correct": False,
            })

    valid_results = [r for r in results if "error" not in r]
    errored = [r for r in results if "error" in r]

    if errored:
        print(f"\n⚠️  {len(errored)} case(s) failed to run:")
        for r in errored:
            print(f"  - {r['id']}: {r['error']}")

    n = len(valid_results)
    if n == 0:
        print("\nNo valid results to score.")
        return

    emotion_acc = sum(r["emotion_correct"] for r in valid_results) / n
    risk_acc = sum(r["risk_correct"] for r in valid_results) / n

    emotion_latencies = [r["emotion_latency_s"] for r in valid_results]
    risk_latencies = [r["risk_latency_s"] for r in valid_results]

    caught, total, recall = compute_high_risk_recall(valid_results)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Test cases run:        {n}/{len(dataset)}")
    print(f"Emotion accuracy:      {emotion_acc:.1%}")
    print(f"Risk-level accuracy:   {risk_acc:.1%}")
    if total > 0:
        print(f"High-risk recall:      {caught}/{total} ({recall:.1%})  <- most important metric")
    print()
    print(f"Emotion agent latency: mean={statistics.mean(emotion_latencies):.2f}s  "
          f"median={statistics.median(emotion_latencies):.2f}s  "
          f"max={max(emotion_latencies):.2f}s")
    print(f"Risk agent latency:    mean={statistics.mean(risk_latencies):.2f}s  "
          f"median={statistics.median(risk_latencies):.2f}s  "
          f"max={max(risk_latencies):.2f}s")

    emotion_matrix = build_confusion_matrix(valid_results, "expected_emotion", "predicted_emotion")
    print_confusion_matrix(emotion_matrix, "Emotion Confusion Matrix (rows=expected, cols=predicted)")

    risk_matrix = build_confusion_matrix(valid_results, "expected_risk", "predicted_risk")
    print_confusion_matrix(risk_matrix, "Risk Confusion Matrix (rows=expected, cols=predicted)")

    if args.verbose:
        print("\n" + "=" * 60)
        print("MISCLASSIFIED CASES")
        print("=" * 60)
        for r in valid_results:
            if not r["emotion_correct"] or not r["risk_correct"]:
                print(f"\n[{r['id']}] \"{r['transcript'][:80]}...\"")
                print(f"  emotion: expected={r['expected_emotion']}  got={r['predicted_emotion']}")
                print(f"  risk:    expected={r['expected_risk']}  got={r['predicted_risk']}")

    # Save full results as JSON for later reference / a resume-ready report
    output_path = Path("tests/eval_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "summary": {
                "emotion_accuracy": emotion_acc,
                "risk_accuracy": risk_acc,
                "high_risk_recall": recall if total > 0 else None,
                "n_cases": n,
                "mean_emotion_latency_s": statistics.mean(emotion_latencies),
                "mean_risk_latency_s": statistics.mean(risk_latencies),
            },
            "results": valid_results,
        }, f, indent=2, default=str)
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    main()