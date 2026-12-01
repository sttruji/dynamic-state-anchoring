"""Report the key-repulsion runs next to the held-out study's existing GPT-2 arms, without retraining those.

    python scripts/key_repulsion/report.py <evals folder> [--reference results/latent_gate/heldout_scale]

<evals folder> holds <model>-<arm>-s<seed>/<dataset>.jsonl from heldout_eval.py, for models codi-gpt2 and simcot-gpt2 and
arms ctrl and rep. The reference folder holds the base models' and Stage 1 ft6's records on the same questions. Tests are
exact two-sided paired sign tests; intervals are 95% Wald intervals on the paired accuracy difference, in points (as in
heldout_report.py). With two seeds, "pooled" pairs each question once per seed.

The questions, written before any run (personal exploration, not the course report's preregistration):
  M  mechanism: rep's share of latent entries 7-24 that are near-copies (soft dedup's test) is under half of ctrl's
  Q1 drift: rep plain@24 beats ctrl plain@24 (p < 0.05)
  Q2 against the training-free fix: rep plain@24 vs base dedup_soft@24, and vs ctrl dedup_soft@24 (same fine-tune)
  Q3 gain: rep plain at 12, 16 or 24 beats base plain@6 (p < 0.05 / 3)
  Q4 cost at the trained depth: rep plain@6 vs ctrl plain@6
"""
import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("evals", type=Path)
parser.add_argument("--reference", type=Path, default=Path("results/latent_gate/heldout_scale"))
args = parser.parse_args()
PRIMARY = ("gsm8k_test", "gsm_hard", "multiarith")
POOLS = {"primary (gsm8k_test + gsm_hard + multiarith)": PRIMARY, "secondary (svamp)": ("svamp",),
         "validation (gsm8k_valid)": ("gsm8k_valid",)}
MODELS = ("codi-gpt2", "simcot-gpt2")
SEEDS = (7, 8)


def sign_p(x, y):
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def load(folder: Path, datasets):
    rows = []
    for dataset in datasets:
        path = folder / f"{dataset}.jsonl"
        if not path.exists():
            return None
        rows += sorted((json.loads(line) for line in path.read_text().splitlines()), key=lambda r: r["id"])
    return rows


def cell(rows, policy, depth):
    """{question id: correct} for one policy and depth, or None if the run did not score it."""
    if rows is None or str(depth) not in rows[0].get(policy, {}):
        return None
    return {r["id"]: r[policy][str(depth)]["correct"] for r in rows}


def compare(label, pairs_a, pairs_b, alpha=0.05):
    """pairs_a / pairs_b: lists of correctness lists, matched one to one (one per seed)."""
    if any(a is None for a in pairs_a) or any(b is None for b in pairs_b) or not pairs_a:
        print(f"  {label}: missing")
        return None
    if any(a.keys() != b.keys() for a, b in zip(pairs_a, pairs_b)):
        print(f"  {label}: the two runs scored different questions; finish both evaluations first")
        return None
    pairs = [(a[i], b[i]) for a, b in zip(pairs_a, pairs_b) for i in a]
    n = len(pairs)
    x = sum(p and not q for p, q in pairs)
    y = sum(q and not p for p, q in pairs)
    diff = (x - y) / n
    half = 1.96 * math.sqrt(max(0.0, x + y - (x - y) ** 2 / n)) / n
    p = sign_p(x, y)
    mark = f"  [p < {alpha:.3g}]" if p < alpha else ""
    print(f"  {label}: {sum(a for a, _ in pairs)} vs {sum(b for _, b in pairs)} of {n}; +{x}/-{y}, p={p:.3g}, "
          f"difference {100 * diff:+.1f} points [{100 * (diff - half):+.1f}, {100 * (diff + half):+.1f}]{mark}")
    return {"x": x, "y": y, "p": p, "diff": 100 * diff}


def copy_share(rows, depth):
    """Share of latent entries 7..depth whose fed latent is a near-copy of an earlier one (dedup_soft's `repeats`)."""
    if rows is None or str(depth) not in rows[0].get("dedup_soft", {}):
        return None
    later = depth - 6
    return sum(sum(j > 6 for j in r["dedup_soft"][str(depth)]["repeats"]) for r in rows) / (later * len(rows))


def attention_1_6(rows, depth):
    """Mean over questions and layers of the answer's first-token attention share on latents 1..6 (with --attention)."""
    if rows is None or "attn" not in rows[0].get("plain", {}).get(str(depth), {}):
        return None
    shares = [sum(r["plain"][str(depth)]["attn"]["latent_1_6"]) / len(r["plain"][str(depth)]["attn"]["latent_1_6"])
              for r in rows]
    return sum(shares) / len(shares)


verdicts = []
for model in MODELS:
    arms = {(arm, seed): args.evals / f"{model}-{arm}-s{seed}" for arm in ("ctrl", "rep") for seed in SEEDS}
    arms = {k: v for k, v in arms.items() if v.exists()}
    if not arms:
        continue
    seeds = sorted({seed for (arm, seed) in arms if (("ctrl", seed) in arms and ("rep", seed) in arms)})
    print(f"\n== {model}  (seeds with both arms: {seeds or 'none'})")
    for pool, datasets in POOLS.items():
        base = load(args.reference / model, datasets)
        ft6 = load(args.reference / f"{model}-ft6", datasets)
        new = {k: load(v, datasets) for k, v in arms.items()}
        if not any(rows is not None for rows in new.values()):
            continue
        n = len(next(rows for rows in new.values() if rows is not None))
        print(f" {pool}, n={n}, correct:")
        print(f"   {'arm':14}" + "".join(f"{c:>9}" for c in ("plain@6", "@12", "@16", "@24", "dedup@12", "@16", "@24")) +
              "   near-copies 7-24")
        for name, rows in [("base", base), ("ft6 (Stage 1)", ft6)] + [(f"{a}-s{s}", r) for (a, s), r in sorted(new.items())]:
            if rows is None:
                continue
            counts = [cell(rows, "plain", d) for d in (6, 12, 16, 24)] + [cell(rows, "dedup_soft", d) for d in (12, 16, 24)]
            share = copy_share(rows, 24)
            print(f"   {name:14}" + "".join(f"{sum(c.values()) if c is not None else '-':>9}" for c in counts) +
                  (f"   {share:.0%}" if share is not None else ""))
        attention = [(name, attention_1_6(rows, 6), attention_1_6(rows, 24))
                     for name, rows in [("base", base)] + [(f"{a}-s{s}", r) for (a, s), r in sorted(new.items())]]
        if any(a6 is not None and a24 is not None for _, a6, a24 in attention):
            print("   answer's attention on latents 1-6 (mean over layers), plain@6 -> plain@24:")
            for name, a6, a24 in attention:
                if a6 is not None and a24 is not None:
                    print(f"     {name:14} {a6:.3f} -> {a24:.3f}")
        if not seeds:
            continue
        ctrl = [new[("ctrl", s)] for s in seeds]
        rep = [new[("rep", s)] for s in seeds]
        if any(r is None for r in ctrl + rep):
            continue
        both = lambda runs, policy, depth: [cell(r, policy, depth) for r in runs]
        base_each = lambda policy, depth: [cell(base, policy, depth)] * len(seeds)
        tag = "pooled over seeds " + ",".join(map(str, seeds)) if len(seeds) > 1 else f"seed {seeds[0]}"
        print(f" tests ({tag}):")
        rep_share = [copy_share(r, 24) for r in rep]
        ctrl_share = [copy_share(r, 24) for r in ctrl]
        m = sum(rep_share) / len(rep_share) < 0.5 * sum(ctrl_share) / len(ctrl_share)
        print(f"  M  near-copies among entries 7-24 at 24 steps: rep {sum(rep_share) / len(rep_share):.0%} vs "
              f"ctrl {sum(ctrl_share) / len(ctrl_share):.0%} => {'holds' if m else 'fails'}")
        q1 = compare("Q1 rep plain@24 vs ctrl plain@24", both(rep, "plain", 24), both(ctrl, "plain", 24))
        compare("Q2 rep plain@24 vs base dedup_soft@24", both(rep, "plain", 24), base_each("dedup_soft", 24))
        compare("Q2 rep plain@24 vs ctrl dedup_soft@24", both(rep, "plain", 24), both(ctrl, "dedup_soft", 24))
        compare("   rep dedup_soft@24 vs ctrl dedup_soft@24", both(rep, "dedup_soft", 24), both(ctrl, "dedup_soft", 24))
        gains = [compare(f"Q3 rep plain@{d} vs base plain@6", both(rep, "plain", d), base_each("plain", 6), alpha=0.05 / 3)
                 for d in (12, 16, 24)]
        compare("Q4 rep plain@6 vs ctrl plain@6", both(rep, "plain", 6), both(ctrl, "plain", 6))
        compare("   ctrl plain@24 vs ft6 plain@24 (random depth alone)", both(ctrl, "plain", 24),
                [cell(ft6, "plain", 24)] * len(seeds))
        compare("   ctrl plain@24 vs ctrl plain@6 (drift left after the fine-tune)", both(ctrl, "plain", 24),
                both(ctrl, "plain", 6))
        compare("   rep plain@24 vs rep plain@6 (drift left with the penalty)", both(rep, "plain", 24), both(rep, "plain", 6))
        if datasets == PRIMARY:
            q1_ok = q1 is not None and q1["p"] < 0.05 and q1["diff"] > 0
            gain = any(g is not None and g["p"] < 0.05 / 3 and g["diff"] > 0 for g in gains)
            verdicts.append(f"{model}: mechanism {'yes' if m else 'no'}; penalty cuts the drift "
                            f"{'yes' if q1_ok else 'no'}; gain over 6 steps {'yes' if gain else 'no'}")
print("\nVerdicts (primary pool)")
for line in verdicts or ["  no model has both arms evaluated yet"]:
    print("  " + line)
