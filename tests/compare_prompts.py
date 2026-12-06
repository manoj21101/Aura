"""
Compare the early emotion prompt with the current one on held-out messages.

The 32 messages in eval_dataset.json were used to tune the current prompt,
so they cannot show how it behaves on new text. holdout_dataset.json has 50
different messages. Do not tune the prompt on them.

Run from the project root:
    python tests/compare_prompts.py --limit 2      # quick check, 4 requests
    python tests/compare_prompts.py                # full run, 100 requests
    python tests/compare_prompts.py --dev          # the 32 tuning messages, 64 requests
    python tests/compare_prompts.py --pause 20     # wait 20s between requests

Use --pause with free API plans that limit tokens per minute.

Progress is saved after every message. If you hit a rate limit, run the same
command again later and it continues from where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loguru import logger

logger.remove()  # keep long tracebacks off the screen; this script prints short errors

import agents.emotion_agent as emotion_module
from agents.emotion_agent import emotion_agent
from agents.risk_agent import risk_agent
from services.llm_service import llm_service

TESTS = ROOT / "tests"
DATASETS = {
    "holdout": (TESTS / "holdout_dataset.json", TESTS / "holdout_results.json"),
    "dev": (TESTS / "eval_dataset.json", TESTS / "dev_comparison_results.json"),
}
PROMPTS = {
    "baseline": (TESTS / "baseline_emotion_prompt.txt").read_text(encoding="utf-8"),
    "current": emotion_module.EMOTION_PROMPT,
}


def fingerprint(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def run_case(case: dict, version: str) -> dict:
    emotion_module.EMOTION_PROMPT = PROMPTS[version]
    start = time.perf_counter()
    emotion = emotion_agent.analyse(case["transcript"])
    latency = time.perf_counter() - start
    return {
        "id": case["id"],
        "prompt": version,
        "predicted_emotion": emotion.label.value,
        "predicted_risk": risk_agent.analyse(emotion).value,
        "stress_score": emotion.stress_score,
        "latency_s": round(latency, 2),
        "model": llm_service._model_name,
        "fingerprint": fingerprint(PROMPTS[version], case["transcript"]),
    }


def reason(exc: Exception) -> str:
    """Return the underlying API error on one short line."""
    return " ".join(str(exc.__cause__ or exc).split())[:220]


def ratio(hits: int, total: int) -> str:
    return f"{hits}/{total} ({hits / total:.0%})" if total else "n/a"


def report(cases: list[dict], results: dict) -> None:
    # Score only messages that both prompts finished, so the comparison is fair.
    paired = [c for c in cases if all((c["id"], v) in results for v in PROMPTS)]
    print(f"\nMessages completed with both prompts: {len(paired)}/{len(cases)}")
    if not paired:
        return
    for version in PROMPTS:
        rows = [(c, results[(c["id"], version)]) for c in paired]
        moderate = [r for c, r in rows if c["expected_risk"] == "moderate"]
        high = [r for c, r in rows if c["expected_risk"] == "high"]
        print(f"\n{version.upper()}")
        print("  Over-escalation (moderate -> high):",
              ratio(sum(r["predicted_risk"] == "high" for r in moderate), len(moderate)))
        print("  High-risk recall:                  ",
              ratio(sum(r["predicted_risk"] == "high" for r in high), len(high)))
        print("  Risk accuracy:                     ",
              ratio(sum(r["predicted_risk"] == c["expected_risk"] for c, r in rows), len(rows)))
        print("  Emotion accuracy:                  ",
              ratio(sum(r["predicted_emotion"] == c["expected_emotion"] for c, r in rows), len(rows)))
        print(f"  Median latency:                     {statistics.median(r['latency_s'] for _, r in rows):.1f}s")
        missed = [c["id"] for c, r in rows
                  if c["expected_risk"] == "high" and r["predicted_risk"] != "high"]
        if missed:
            print("  Missed high-risk messages:         ", ", ".join(missed))

    models = sorted({results[(c["id"], v)]["model"] for c in paired for v in PROMPTS})
    print("\nModels used:", ", ".join(models))
    if len(models) > 1:
        print("WARNING: more than one model answered, so the difference may come from the")
        print("model, not the prompt. Set one model in LLM_MODEL and run with --fresh.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only run the first N messages")
    parser.add_argument("--fresh", action="store_true", help="ignore saved progress")
    parser.add_argument("--dev", action="store_true", help="use the 32 tuning messages instead")
    parser.add_argument("--pause", type=float, default=0, help="seconds to wait between requests")
    args = parser.parse_args()

    dataset, output = DATASETS["dev" if args.dev else "holdout"]
    print(f"Dataset: {dataset.name}")
    all_cases = json.loads(dataset.read_text(encoding="utf-8"))
    cases = all_cases[: args.limit] if args.limit else all_cases
    by_id = {c["id"]: c for c in all_cases}

    results: dict = {}
    if output.exists() and not args.fresh:
        for row in json.loads(output.read_text(encoding="utf-8")):
            case = by_id.get(row["id"])
            # Reuse a saved answer only if the model, prompt and message are the same.
            if case and row["model"] in llm_service._model_chain and row["fingerprint"] == fingerprint(PROMPTS[row["prompt"]], case["transcript"]):
                results[(row["id"], row["prompt"])] = row

    failures = 0
    requested = False
    for case in cases:
        for version in PROMPTS:
            key = (case["id"], version)
            if key in results:
                continue
            if requested and args.pause:
                time.sleep(args.pause)
            requested = True
            try:
                results[key] = run_case(case, version)
                failures = 0
            except Exception as exc:
                failures += 1
                print(f"{case['id']} [{version}] failed: {reason(exc)}")
                blocked = any(f"Error code: {code}" in reason(exc) for code in (401, 402, 403))
                if blocked:
                    print("\nStopped: the API rejected your key or account. Waiting will not fix this.")
                elif failures >= 3:
                    print("\nStopped after 3 failures in a row. Progress is saved; try again later.")
                if blocked or failures >= 3:
                    report(cases, results)
                    sys.exit(1)
                continue
            output.write_text(json.dumps(list(results.values()), indent=2), encoding="utf-8")
            print(f"{case['id']} [{version}] done")

    report(cases, results)


if __name__ == "__main__":
    main()
