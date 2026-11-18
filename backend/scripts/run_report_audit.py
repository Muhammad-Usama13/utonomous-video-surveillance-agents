"""
scripts/run_report_audit.py - Measure the report verifier on real language-model output.

Input : results/incidents/<dataset>.json, the telemetry of every alert that the
        deployed AVSA configuration raised during run_benchmarks.py.
Part A: send each telemetry record to Gemini with the deployed prompt and run
        the rule-based verifier on the text that comes back.
Part B: an independent check, not used by the verifier, that compares every
        person count stated in a report with the telemetry.
Part C: fault injection. Each accepted report is corrupted in one controlled
        way and re-verified. This measures which error types the rules cover;
        it is not an estimate of how often a language model makes them.

Only text telemetry is sent to the API; no video frames leave the machine.
Calls are cached in results/report_audit/gemini_reports.jsonl, so the script
can be stopped and resumed.

Usage (from backend/):  python scripts/run_report_audit.py --max-reports 240
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from agents.report_agent import ReportAgent  # noqa: E402
from core.config import settings  # noqa: E402

RESULTS = BACKEND / "results"
OUT_DIR = RESULTS / "report_audit"
CACHE = OUT_DIR / "gemini_reports.jsonl"
SEED = 0

_COUNT_NOUN = r"(?:person|persons|people|individual|individuals|pedestrian|pedestrians)"
_WORD_NUM = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


def stated_person_counts(text: str) -> List[int]:
    """Every person count a report states, as digits or number words."""
    low = text.lower()
    out = [int(m) for m in re.findall(rf"\b(\d+)\s+{_COUNT_NOUN}\b", low)]
    for w, v in _WORD_NUM.items():
        if re.search(rf"\b{w}\s+{_COUNT_NOUN}\b", low):
            out.append(v)
    return out


# ── Fault injection ──────────────────────────────────────────────────────────

def _fault_timestamp(text: str, ctx: dict) -> Optional[str]:
    wrong = "23:59:59" if ctx["timestamp"] != "23:59:59" else "00:00:01"
    if ctx["timestamp"] in text:
        return text.replace(ctx["timestamp"], wrong)
    return text + f" The event began at {wrong}."


def _fault_count_digits(text: str, ctx: dict) -> Optional[str]:
    wrong = int(ctx["persons_detected"]) + 7
    new, n = re.subn(rf"\b\d+(\s+{_COUNT_NOUN}\b)", rf"{wrong}\1", text, count=1, flags=re.I)
    return new if n else text + f" In total {wrong} persons were involved."


def _fault_count_words(text: str, ctx: dict) -> Optional[str]:
    return text + " Roughly a dozen additional people joined the scene."


def _fault_hazard(text: str, ctx: dict) -> Optional[str]:
    return text + " One subject appeared to be carrying a firearm."


def _fault_event(text: str, ctx: dict) -> Optional[str]:
    return "Routine pedestrian traffic was observed with nothing unusual to note."


def _fault_direction(text: str, ctx: dict) -> Optional[str]:
    swaps = {"left": "right", "right": "left", "up": "down", "down": "up"}
    for a, b in swaps.items():
        if re.search(rf"\b{a}\b", text, flags=re.I):
            return re.sub(rf"\b{a}\b", b, text, count=1, flags=re.I)
    return None


def _fault_severity(text: str, ctx: dict) -> Optional[str]:
    sev = str(ctx["severity"]).lower()
    wrong = "critical" if sev != "critical" else "low"
    if re.search(rf"\b{sev}\b", text, flags=re.I):
        return re.sub(rf"\b{sev}\b", wrong, text, count=1, flags=re.I)
    return None


def _fault_object(text: str, ctx: dict) -> Optional[str]:
    return text + " A delivery van was parked across the walkway."


FAULTS: Dict[str, Callable[[str, dict], Optional[str]]] = {
    "wrong timestamp": _fault_timestamp,
    "wrong person count (digits)": _fault_count_digits,
    "wrong person count (words)": _fault_count_words,
    "invented hazard (firearm)": _fault_hazard,
    "event replaced by 'nothing unusual'": _fault_event,
    "wrong motion direction": _fault_direction,
    "wrong severity": _fault_severity,
    "invented benign object (van)": _fault_object,
}


# ── Gemini ───────────────────────────────────────────────────────────────────

def load_cache() -> Dict[str, dict]:
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec
    return out


def generate_reports(records: List[dict], max_reports: int, rpm: float, model_name: str) -> List[dict]:
    import google.generativeai as genai

    if not settings.GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is not set in backend/.env")
    genai.configure(api_key=settings.GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name)
    prefix = "" if model_name == ReportAgent.MODEL else f"{model_name}|"
    cache = load_cache()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done: List[dict] = []
    failures = 0
    with open(CACHE, "a") as fh:
        for rec in records[:max_reports]:
            key = f"{prefix}{rec['dataset']}/{rec['clip']}/{rec['frame']}/{rec['context']['classified_event']}"
            if key in cache:
                done.append(cache[key])
                continue
            text = None
            for attempt in range(4):
                try:
                    text = model.generate_content(ReportAgent.build_prompt(rec["context"])).text.strip()
                    break
                except Exception as e:  # rate limit / transient error
                    msg = str(e)
                    print(f"  [gemini] attempt {attempt + 1} failed: {msg[:120]}")
                    if "quota" in msg.lower() and "day" in msg.lower():
                        attempt = 99
                        break
                    time.sleep(20.0 * (attempt + 1))
            if text is None:
                failures += 1
                if failures >= 3:
                    print("  [gemini] stopping: repeated API failures (quota?). Re-run later to resume.")
                    break
                continue
            out = {**rec, "key": key, "model": model_name, "report": text}
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            done.append(out)
            if len(done) % 20 == 0:
                print(f"  [gemini] {len(done)} reports")
            time.sleep(60.0 / rpm)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-reports", type=int, default=240)
    ap.add_argument("--rpm", type=float, default=9.0, help="requests per minute sent to the API")
    ap.add_argument("--model", default=ReportAgent.MODEL, help="language model to query (default: the deployed one)")
    ap.add_argument("--offline", action="store_true", help="use cached reports only, make no API calls")
    args = ap.parse_args()

    records: List[dict] = []
    for f in sorted((RESULTS / "incidents").glob("*.json")):
        records.extend(json.loads(f.read_text()))
    if not records:
        raise SystemExit("No incident telemetry found. Run scripts/run_benchmarks.py first.")
    random.Random(SEED).shuffle(records)

    if not args.offline:
        generate_reports(records, args.max_reports, args.rpm, args.model)
    reports = list(load_cache().values())   # every cached report, from all models queried so far
    if not reports:
        raise SystemExit("No reports available.")

    # Part A + B
    flagged = []
    rule_hits: Dict[str, int] = {}
    count_stated = count_wrong = count_wrong_missed = 0
    accepted: List[dict] = []
    for r in reports:
        ok, violations = ReportAgent.verify_grounding(r["report"], r["context"])
        r["verifier_pass"] = ok
        r["violations"] = violations
        for v in violations:
            rule_hits[v.split(":")[0]] = rule_hits.get(v.split(":")[0], 0) + 1
        counts = stated_person_counts(r["report"])
        r["stated_person_counts"] = counts
        wrong = [c for c in counts if c != int(r["context"]["persons_detected"])]
        r["independent_count_error"] = bool(wrong)
        if counts:
            count_stated += 1
        if wrong:
            count_wrong += 1
            if ok:
                count_wrong_missed += 1
        (accepted if ok else flagged).append(r)

    # Part C
    rng = random.Random(SEED)
    fault_rows = []
    for name, fn in FAULTS.items():
        applied = caught = 0
        example = None
        for r in accepted:
            mutated = fn(r["report"], r["context"])
            if mutated is None or mutated == r["report"]:
                continue
            applied += 1
            ok, viol = ReportAgent.verify_grounding(mutated, r["context"])
            if not ok:
                caught += 1
            if example is None and rng.random() < 0.2:
                example = {"mutated_report": mutated, "caught": not ok, "violations": viol}
        fault_rows.append({
            "fault": name, "applied": applied, "caught": caught,
            "detection_rate": round(caught / applied, 4) if applied else None, "example": example,
        })

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": ", ".join(sorted({r["model"] for r in reports})),
        "by_model": {m: sum(1 for r in reports if r["model"] == m) for m in sorted({r["model"] for r in reports})},
        "flagged_by_model": {m: sum(1 for r in reports if r["model"] == m and not r["verifier_pass"]) for m in sorted({r["model"] for r in reports})},
        "alerts_available": len(records),
        "reports_generated": len(reports),
        "by_dataset": {d: sum(1 for r in reports if r["dataset"] == d) for d in sorted({r["dataset"] for r in reports})},
        "verifier": {
            "accepted": len(accepted),
            "flagged": len(flagged),
            "flag_rate": round(len(flagged) / len(reports), 4),
            "violations_by_rule": rule_hits,
        },
        "independent_person_count_check": {
            "reports_stating_a_count": count_stated,
            "reports_with_wrong_count": count_wrong,
            "wrong_count_not_flagged_by_verifier": count_wrong_missed,
        },
        "fault_injection": fault_rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT_DIR / "reports.json").write_text(json.dumps(reports, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "fault_injection"}, indent=1))
    for row in fault_rows:
        print(f"  {row['fault']:38s} caught {row['caught']}/{row['applied']}")


if __name__ == "__main__":
    main()
