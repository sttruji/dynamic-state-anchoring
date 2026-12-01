"""Freeze the ASDiv confirmation set: which ASDiv problems are dropped, and why.

Plan: results/latent_gate/confirm/PLAN.md. Run once, before any model is scored on ASDiv; the output is committed and
`dsa/bench/data.py` applies it when building eval/asdiv.jsonl.

    python scripts/latent_gate/confirm_overlap.py --raw-dir <scratch dir> [--output provenance/asdiv_overlap.json]

Every source is pinned (ASDiv v1.0 by commit and sha256, the Hugging Face sets by revision, GSM8K-Aug by the LOTUS
manifest). A problem is kept when its gold answer is one number, optionally followed by a unit in parentheses, and no
question the project has used, for training or for evaluation, is:
    - the same after normalization (lowercase, alphanumeric tokens only, commas removed);
    - a near-copy: token Jaccard >= 0.8;
    - a variant: token Jaccard >= 0.5 with the same multiset of numbers.
Later exact duplicates within ASDiv are dropped too. The search is exact, not sampled: a question with Jaccard >= 0.8
against another shares at least one of its floor(0.2 * |tokens|) + 1 rarest tokens with it, and variants are looked up
by their number multiset.

The output also lists kept problems whose best Jaccard against SVAMP is at least 0.5 (SVAMP was built from ASDiv-A), for
the sensitivity analysis fixed in the plan.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dsa.bench import data as bench_data

USED_HF = {
    "svamp": ("ChilleD/SVAMP", "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef", ["train.json", "test.json"]),
    "multiarith": ("ChilleD/MultiArith", "144d44c3fb87c0b9097ac9593c789e716a282e3e", ["train.json", "test.json"]),
    "gsm_hard": ("reasoning-machines/gsm-hard", "960448f73503112d4226baeb8eb41d3fb5ae2506", ["gsmhardv2.jsonl"]),
}
NEAR, VARIANT = 0.8, 0.5


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))


def numbers(text: str) -> tuple[str, ...]:
    return tuple(sorted(re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def used_questions(raw: Path) -> dict[str, list[str]]:
    """Every question the project has trained or evaluated on, by source."""
    from huggingface_hub import hf_hub_download
    from dsa.data.pilot_prepare import download_verified, load_pinned_manifest

    used: dict[str, list[str]] = {}
    for name, (repo, revision, files) in USED_HF.items():
        for filename in files:
            path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                                        local_dir=raw / repo.replace("/", "__")))
            text = path.read_text(encoding="utf-8")
            rows = ([json.loads(line) for line in text.splitlines() if line.strip()] if filename.endswith(".jsonl")
                    else json.loads(text))
            key = f"{name}/{filename.split('.')[0]}"
            if name == "svamp":
                used[key] = [f"{r['Body'].strip()} {r['Question'].strip()}" for r in rows]
            elif name == "multiarith":
                used[key] = [r["question"] for r in rows]
            else:
                used[key] = [r["input"] for r in rows]
    for split, expected in load_pinned_manifest()["splits"].items():  # GSM8K-Aug: training corpus, valid and test
        path = raw / "gsm8k_aug" / f"{split}.txt"
        download_verified(expected["url"], path, expected)
        used[f"gsm8k_aug/{split}"] = [line.split("||")[0] for line in path.read_text(encoding="utf-8").splitlines()]
    return used


def screen(problems: list[dict], used: dict[str, list[str]]) -> dict:
    """Apply the plan's rules to ASDiv problems against the used questions."""
    index = [(source, set(tokens(q)), numbers(q), " ".join(tokens(q))) for source, qs in used.items() for q in qs]
    exact = collections.defaultdict(set)
    postings, by_numbers, frequency = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
    for i, (source, toks, nums, key) in enumerate(index):
        exact[key].add(source)
        frequency.update(toks)
        for token in toks:
            postings[token].append(i)
        by_numbers[nums].append(i)
    svamp = [toks for source, toks, _, _ in index if source.startswith("svamp/")]

    excluded, svamp_related, seen = [], [], {}
    counts = collections.Counter()

    def drop(problem, reason, **detail):
        excluded.append({"source_id": problem["source_id"], "reason": reason} | detail)
        counts[reason] += 1

    for problem in problems:
        if not bench_data.ASDIV_NUMERIC.match(problem["answer"]):
            drop(problem, "not one number", answer=problem["answer"])
            continue
        key = " ".join(tokens(problem["question"]))
        if key in seen:
            drop(problem, "duplicate within ASDiv", of=seen[key])
            continue
        seen[key] = problem["source_id"]
        if key in exact:
            drop(problem, "exact", sources=sorted(exact[key]))
            continue
        toks, nums = set(tokens(problem["question"])), numbers(problem["question"])
        rare = sorted(toks, key=lambda t: (frequency[t], t))[:int(0.2 * len(toks)) + 1]
        near = max(((jaccard(toks, index[i][1]), index[i][0]) for t in rare for i in postings[t]), default=(0.0, ""))
        variant = max(((jaccard(toks, index[i][1]), index[i][0]) for i in by_numbers[nums]), default=(0.0, ""))
        if near[0] >= NEAR:
            drop(problem, "near-copy", source=near[1], jaccard=round(near[0], 4))
        elif variant[0] >= VARIANT:
            drop(problem, "variant", source=variant[1], jaccard=round(variant[0], 4))
        else:
            best = max(jaccard(toks, other) for other in svamp)
            if best >= VARIANT:
                svamp_related.append({"source_id": problem["source_id"], "jaccard": round(best, 4)})
    return {"counts": dict(counts) | {"kept": len(problems) - len(excluded)}, "excluded": excluded,
            "svamp_related_kept": svamp_related}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="where pinned sources are downloaded")
    parser.add_argument("--output", type=Path, default=bench_data.ASDIV_OVERLAP)
    args = parser.parse_args()
    problems = bench_data.asdiv_problems(bench_data.ensure_asdiv(args.raw_dir))
    used = used_questions(args.raw_dir)
    report = {"schema": "asdiv_overlap_v1", "asdiv": bench_data.ASDIV_SOURCE | {"problems": len(problems)},
              "used_sources": {k: len(v) for k, v in used.items()},
              "rules": {"numeric_answer": bench_data.ASDIV_NUMERIC.pattern, "near_copy_jaccard": NEAR,
                        "variant_jaccard_same_numbers": VARIANT}} | screen(problems, used)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], indent=1))
    print(f"Kept problems related to SVAMP (Jaccard >= {VARIANT}): {len(report['svamp_related_kept'])}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
