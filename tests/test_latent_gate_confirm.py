"""The ASDiv confirmation study (results/latent_gate/confirm/PLAN.md): the data screen, the dataset builder, the report's
rules, and the frozen files agreeing with each other. No downloads, no GPU."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/latent_gate"))

import confirm_overlap  # noqa: E402
import confirm_report  # noqa: E402
from dsa.bench import data as bench_data  # noqa: E402

XML = """<?xml version="1.0" encoding="UTF-8" ?>
<Machine-Reading-Corpus-File><ProblemSet>
 <Problem ID="nluds-0001" Grade="1" Source="x"><Body>Seven red apples and  two green apples
 are in the basket.</Body><Question>How many apples are in the basket? </Question>
 <Solution-Type>Addition</Solution-Type><Answer>9 (apples)</Answer><Formula>7+2=9</Formula></Problem>
 <Problem ID="nluds-0002" Grade="2" Source="x"><Body>A rope is 2.5 m long.</Body><Question>How long are 2 ropes?</Question>
 <Solution-Type>Multiplication</Solution-Type><Answer>5.0 (m)</Answer><Formula>2.5*2=5</Formula></Problem>
 <Problem ID="nluds-0003" Grade="2" Source="x"><Body>Tom has 3 cats and Ann has 2.</Body><Question>Who has more?</Question>
 <Solution-Type>Comparison</Solution-Type><Answer>Tom</Answer><Formula>3&gt;2</Formula></Problem>
</ProblemSet></Machine-Reading-Corpus-File>
"""


def problem(source_id, question, answer="4"):
    return {"source_id": source_id, "question": question, "answer": answer}


class ScreenTests(unittest.TestCase):
    USED = {
        "multiarith/test": ["Sam had 4 marbles and found 3 more. How many marbles does Sam have now?"],
        "svamp/train": ["Mary has 12 pencils and gives 5 pencils to her brother. How many pencils does Mary have left?"],
        "gsm8k_aug/train": ["A bakery sells 24 muffins each morning and 18 muffins each afternoon. "
                            "How many muffins does it sell in a day?"],
    }

    def screen(self, problems):
        return confirm_overlap.screen(problems, self.USED)

    def test_every_reason_and_a_clean_keep(self):
        problems = [
            problem("a1", "Sam had 4 marbles and found 3 more. How many marbles does Sam have now?"),  # exact
            problem("a2", "Sam had 4 marbles and he found 3 more. How many marbles does Sam have now?"),  # near-copy
            problem("a3", "A bakery sells 24 muffins in the morning and 18 muffins in the afternoon. "
                          "How many muffins are sold each day?"),  # variant: Jaccard 0.70, same numbers
            problem("a4", "A train travels 60 miles per hour for 2 hours. How far does it go?", "120"),  # clean
            problem("a5", "Who is taller, Ann or Bob?", "Ann"),  # not one number
            problem("a6", "A train travels 60 miles per hour for 2 hours. How far does it go?", "120"),  # duplicate
        ]
        result = self.screen(problems)
        reasons = {e["source_id"]: e["reason"] for e in result["excluded"]}
        self.assertEqual(reasons, {"a1": "exact", "a2": "near-copy", "a3": "variant", "a5": "not one number",
                                   "a6": "duplicate within ASDiv"})
        self.assertEqual(result["counts"]["kept"], 1)

    def test_variant_needs_the_same_numbers(self):
        changed = problem("b1", "A bakery sells 30 muffins in the morning and 18 muffins in the afternoon. "
                                "How many muffins are sold each day?")
        self.assertEqual(self.screen([changed])["counts"]["kept"], 1)

    def test_svamp_relatives_are_kept_but_listed(self):
        relative = problem("c1", "Mary has 20 pencils and gives 7 pencils to her sister. How many pencils are left?")
        result = self.screen([relative])
        self.assertEqual(result["counts"]["kept"], 1)
        self.assertEqual([e["source_id"] for e in result["svamp_related_kept"]], ["c1"])


class BuilderTests(unittest.TestCase):
    def test_parse_and_build_apply_the_frozen_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml, overlap = Path(tmp) / "ASDiv.xml", Path(tmp) / "overlap.json"
            xml.write_text(XML, encoding="utf-8")
            problems = bench_data.asdiv_problems(xml)
            self.assertEqual(problems[0]["question"],
                             "Seven red apples and two green apples are in the basket. How many apples are in the basket?")
            overlap.write_text(json.dumps({"excluded": [{"source_id": "nluds-0003", "reason": "not one number"}]}))
            with mock.patch.object(bench_data, "ASDIV_OVERLAP", overlap), \
                    mock.patch.object(bench_data, "ensure_asdiv", return_value=xml):
                rows = bench_data.build_asdiv(Path(tmp))["eval/asdiv.jsonl"]
            self.assertEqual([(r["id"], r["answer"], r["source_id"]) for r in rows],
                             [("asdiv/all/000001", "9", "nluds-0001"), ("asdiv/all/000002", "5", "nluds-0002")])
            overlap.write_text(json.dumps({"excluded": []}))
            with mock.patch.object(bench_data, "ASDIV_OVERLAP", overlap), \
                    mock.patch.object(bench_data, "ensure_asdiv", return_value=xml), \
                    self.assertRaisesRegex(ValueError, "nluds-0003"):
                bench_data.build_asdiv(Path(tmp))


def rows_from(cells: dict[tuple[str, str], list[bool]]):
    n = len(next(iter(cells.values())))
    rows = [{"id": f"asdiv/all/{i:06d}"} for i in range(n)]
    for (policy, depth), hits in cells.items():
        for row, hit in zip(rows, hits):
            row.setdefault(policy, {})[depth] = {"correct": hit}
    return rows


class ReportTests(unittest.TestCase):
    N = 400

    def cells(self, six, deep, repaired, shift=None):
        """Accuracy patterns as counts of correct answers out of N, first-k correct, so pairs nest."""
        hit = lambda k: [i < k for i in range(self.N)]
        return {("plain", "6"): hit(six), ("plain", "12"): hit(deep), ("plain", "24"): hit(deep),
                ("dedup_soft", "12"): hit(repaired), ("dedup_soft", "24"): hit(repaired),
                ("keep_first", "12"): hit(repaired), ("keep_first", "24"): hit(repaired),
                ("shift", "6"): hit(shift if shift is not None else six),
                ("anchor", "12"): hit(repaired), ("anchor", "24"): hit(repaired),
                ("dedup_anchor", "12"): hit(repaired), ("dedup_anchor", "24"): hit(repaired)}

    def test_drift_and_repair(self):
        verdict = confirm_report.rules("codi-llama1b", rows_from(self.cells(200, 180, 199, shift=185)), out=lambda _: None)
        self.assertTrue(verdict["drift"])
        self.assertTrue(verdict["primary"])
        self.assertEqual(verdict["primary_rule"], "R1")
        self.assertFalse(verdict["gain"])
        self.assertAlmostEqual(verdict["split"]["position"], -3.75)

    def test_repair_that_lands_too_low_fails(self):
        verdict = confirm_report.rules("simcot-gpt2", rows_from(self.cells(200, 170, 185)), out=lambda _: None)
        self.assertTrue(verdict["drift"])
        self.assertFalse(verdict["primary"])
        self.assertFalse(verdict["G-S"])

    def test_claims(self):
        quiet = lambda _: None
        drift_fixed = confirm_report.rules("simcot-llama1b", rows_from(self.cells(200, 180, 199)), out=quiet)
        no_drift = confirm_report.rules("codi-gpt2", rows_from(self.cells(200, 199, 200)), out=quiet)
        self.assertFalse(no_drift["drift"])
        claims = confirm_report.claims({"simcot-llama1b": drift_fixed, "codi-gpt2": no_drift}, out=quiet)
        self.assertTrue(claims["confirmed"])
        self.assertTrue(claims["reanchoring_confirmed"])
        self.assertEqual(claims["no_drift"], ["codi-gpt2"])
        gpt2_only = confirm_report.claims({"codi-gpt2": no_drift}, out=quiet)
        self.assertFalse(gpt2_only["confirmed"])  # the claims need a drifting 1B model

    def test_incomplete_models_are_not_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "codi-gpt2").mkdir()
            rows = rows_from(self.cells(200, 180, 199))
            (Path(tmp) / "codi-gpt2" / "asdiv.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
            out = subprocess.run([sys.executable, str(ROOT / "scripts/latent_gate/confirm_report.py"), tmp,
                                  "--expected", str(self.N), "--data-dir", tmp],
                                 capture_output=True, text=True, check=True).stdout
            self.assertIn("incomplete", out)
            self.assertIn("Nothing scored yet", out)


class FrozenFilesTests(unittest.TestCase):
    def test_plan_hash_lock_and_overlap_agree(self):
        folder = ROOT / "results/latent_gate/confirm"
        recorded = (folder / "PLAN.sha256").read_text().split()[0]
        self.assertEqual(hashlib.sha256((folder / "PLAN.md").read_bytes()).hexdigest(), recorded)
        overlap = json.loads(bench_data.ASDIV_OVERLAP.read_text())
        lock = bench_data.load_lock()["files"]["eval/asdiv.jsonl"]
        self.assertEqual(overlap["counts"]["kept"], lock["rows"])
        self.assertEqual(overlap["asdiv"]["sha256"], bench_data.ASDIV_SOURCE["sha256"])
        excluded = [e["source_id"] for e in overlap["excluded"]]
        self.assertEqual(len(excluded), len(set(excluded)))
        self.assertEqual(overlap["asdiv"]["problems"] - len(excluded), lock["rows"])


if __name__ == "__main__":
    unittest.main()
