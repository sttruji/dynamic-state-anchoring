"""Apply results/latent_gate/confirm/PLAN.md to the ASDiv confirmation runs.

    python scripts/latent_gate/confirm_report.py <folder with <model>/asdiv.jsonl> [--data-dir <dir>] [--verdict <json>]

Models are folders simcot-gpt2, codi-gpt2, codi-llama1b and simcot-llama1b. Tests are exact two-sided paired sign tests;
intervals are 95% Wald intervals on the paired accuracy difference, in points; the noninferiority margin is 2 points. These
are the held-out study's statistics, unchanged. The sensitivity analysis drops the problems that
provenance/asdiv_overlap.json lists as related to SVAMP; it needs eval/asdiv.jsonl (from scripts/setup_data.py) to map
record ids to ASDiv ids and is skipped without it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MARGIN = 2.0
GPT2 = ("simcot-gpt2", "codi-gpt2")
LLAMAS = ("codi-llama1b", "simcot-llama1b")
PRIMARY = {"simcot-gpt2": ("D2", "dedup_soft"), "codi-gpt2": ("D2", "dedup_soft"),
           "codi-llama1b": ("R1", "dedup_anchor"), "simcot-llama1b": ("R1", "dedup_anchor")}


def sign_p(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def cell(rows, policy, depth):
    if not rows or depth not in rows[0].get(policy, {}):
        return None
    return [r[policy][depth]["correct"] for r in rows]


def compare(label, a, b, out=print):
    if a is None or b is None:
        out(f"  {label}: missing")
        return None
    n = len(a)
    x = sum(p and not q for p, q in zip(a, b))
    y = sum(q and not p for p, q in zip(a, b))
    diff = (x - y) / n
    half = 1.96 * math.sqrt(max(0.0, x + y - (x - y) ** 2 / n)) / n
    result = {"a": sum(a), "b": sum(b), "n": n, "x": x, "y": y, "p": sign_p(x, y), "diff": 100 * diff,
              "low": 100 * (diff - half), "high": 100 * (diff + half)}
    out(f"  {label}: {result['a']} vs {result['b']} of {n}; +{x}/-{y}, p={result['p']:.3g}, "
        f"difference {result['diff']:+.1f} points [{result['low']:+.1f}, {result['high']:+.1f}]")
    return result


def repair(rows, name, policy, out=print):
    """The plan's repair rule: policy@24 beats plain@24 at p < 0.05, and its CI against plain@6 stays above -2 points."""
    beats = compare(f"{name} {policy}@24 vs plain@24", cell(rows, policy, "24"), cell(rows, "plain", "24"), out)
    holds = compare(f"{name} {policy}@24 vs plain@6", cell(rows, policy, "24"), cell(rows, "plain", "6"), out)
    if not (beats and holds):
        return None
    ok = beats["x"] > beats["y"] and beats["p"] < 0.05 and holds["low"] > -MARGIN
    out(f"  => {name} {'holds' if ok else 'fails'}")
    return ok


def rules(model, rows, out=print) -> dict:
    """Every rule of the plan for one model's rows; returns the verdicts."""
    verdict = {"n": len(rows)}
    d1 = compare("D1 plain@24 vs plain@6", cell(rows, "plain", "24"), cell(rows, "plain", "6"), out)
    verdict["drift"] = bool(d1) and d1["y"] > d1["x"] and d1["p"] < 0.05
    out(f"  => D1 {'holds' if verdict['drift'] else 'fails'}")
    name, policy = PRIMARY[model]
    verdict["primary_rule"] = name
    verdict["primary"] = repair(rows, f"{name} (primary)", policy, out)
    verdict["D3"] = repair(rows, "D3", "keep_first", out)
    if model in LLAMAS:
        verdict["D2"] = repair(rows, "D2", "dedup_soft", out)
        verdict["R2"] = repair(rows, "R2", "anchor", out)
    repaired = ["dedup_soft"] + (["dedup_anchor"] if model in LLAMAS else [])
    gains = [compare(f"G {p}@{d} vs plain@6", cell(rows, p, d), cell(rows, "plain", "6"), out)
             for p in repaired for d in ("12", "24")]
    verdict["gain"] = any(g and g["x"] > g["y"] and g["p"] < 0.05 / len(gains) for g in gains)
    out(f"  => G (Bonferroni over {len(gains)}, p < {0.05 / len(gains):.4g}): "
        f"{'a deeper policy beats 6 steps' if verdict['gain'] else 'no deeper policy beats 6 steps'}")
    if model == "simcot-gpt2":  # G-S: the SVAMP exception, one preregistered directional test
        gs = compare("G-S dedup_soft@24 vs plain@6", cell(rows, "dedup_soft", "24"), cell(rows, "plain", "6"), out)
        verdict["G-S"] = bool(gs) and gs["x"] > gs["y"] and gs["p"] < 0.05
        out(f"  => G-S {'passes: the SVAMP gain replicates' if verdict['G-S'] else 'fails'}")
    total =compare("split: total, plain@24 vs plain@6", cell(rows, "plain", "24"), cell(rows, "plain", "6"), lambda _: None)
    position = compare("split: position, shift@6 vs plain@6", cell(rows, "shift", "6"), cell(rows, "plain", "6"), lambda _: None)
    content = compare("split: content, plain@24 vs shift@6", cell(rows, "plain", "24"), cell(rows, "shift", "6"), lambda _: None)
    if total and position and content:
        verdict["split"] = {"total": total["diff"], "position": position["diff"], "content": content["diff"]}
        out(f"  descriptive split (points): total {total['diff']:+.1f} = position {position['diff']:+.1f} "
            f"+ content {content['diff']:+.1f}")
    return verdict


def table(rows, out=print):
    for policy in [p for p in rows[0] if isinstance(rows[0][p], dict)]:
        cells = [f"{d}: {sum(r[policy][d]['correct'] for r in rows):4}" for d in sorted(rows[0][policy], key=int)]
        out(f"    {policy:12} " + "  ".join(cells))


def claims(verdicts: dict, out=print) -> dict:
    """The plan's 'what the paper may claim', from the full-set verdicts."""
    drifting = [m for m, v in verdicts.items() if v["drift"]]
    result = {
        "confirmed": bool(drifting) and any(m in LLAMAS for m in drifting)
                     and all(verdicts[m]["primary"] for m in drifting),
        "reanchoring_confirmed": any(m in LLAMAS for m in drifting)
                                 and all(verdicts[m]["primary"] for m in drifting if m in LLAMAS),
        "no_gain": not any(v["gain"] for v in verdicts.values()),
        "no_drift": [m for m, v in verdicts.items() if not v["drift"]],
        "not_replicated": [m for m in drifting if not verdicts[m]["primary"]],
    }
    out("\nWhat the paper may claim (full ASDiv set)")
    for model, v in verdicts.items():
        out(f"  {model}: drift {'yes' if v['drift'] else 'no'}, {v['primary_rule']} "
            f"{'not tested (no drift)' if not v['drift'] else 'holds' if v['primary'] else 'fails'}, "
            f"deeper beats 6 {'yes' if v['gain'] else 'no'}")
    out(f"  The repair is confirmed on an untouched set: {'yes' if result['confirmed'] else 'no'}")
    out(f"  Re-anchoring is confirmed at 1B: {'yes' if result['reanchoring_confirmed'] else 'no'}")
    out(f"  No deeper policy beats 6 steps: {'confirmed' if result['no_gain'] else 'NOT confirmed'}")
    if "G-S" in verdicts.get("simcot-gpt2", {}):
        result["G-S"] = verdicts["simcot-gpt2"]["G-S"]
        out(f"  SIM-CoT GPT-2's SVAMP gain from soft dedup at 24 steps replicates (G-S): {'yes' if result['G-S'] else 'no'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--expected", type=int, help="rows per complete model (default: the lock's count; for tests)")
    args = parser.parse_args()

    from dsa.bench import data as bench_data

    expected = args.expected or bench_data.load_lock()["files"]["eval/asdiv.jsonl"]["rows"]
    related = None
    try:
        rows, _ = bench_data.load_eval_rows("asdiv", args.data_dir)
        flagged = {e["source_id"] for e in json.loads(bench_data.ASDIV_OVERLAP.read_text())["svamp_related_kept"]}
        related = {r["id"] for r in rows if r["source_id"] in flagged}
    except (FileNotFoundError, ValueError) as error:
        print(f"(sensitivity analysis skipped: {error})")

    print(f"ASDiv confirmation; noninferiority margin {MARGIN} points")
    verdicts, sensitivity = {}, {}
    for model in GPT2 + LLAMAS:
        path = args.folder / model / "asdiv.jsonl"
        if not path.exists():
            print(f"\n== {model}: not scored")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != expected:
            print(f"\n== {model}: incomplete, {len(rows)} of {expected} problems; not reported (plan: no partial models)")
            continue
        print(f"\n== {model} (n={len(rows)})")
        table(rows)
        verdicts[model] = rules(model, rows)
        if related is not None:
            kept = [r for r in rows if r["id"] not in related]
            print(f" sensitivity: without the {len(rows) - len(kept)} problems related to SVAMP (n={len(kept)})")
            sensitivity[model] = rules(model, kept)
    if not verdicts:
        print("\nNothing scored yet.")
        return
    result = claims(verdicts)
    if sensitivity:
        agree = all(sensitivity[m]["primary"] == verdicts[m]["primary"] and sensitivity[m]["drift"] == verdicts[m]["drift"]
                    for m in sensitivity)
        print(f"  Sensitivity (without SVAMP-related problems) agrees on drift and the primary rule: {'yes' if agree else 'no'}")
        result["sensitivity_agrees"] = agree
    if args.verdict:
        args.verdict.write_text(json.dumps({"models": verdicts, "sensitivity": sensitivity, "claims": result},
                                           indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
