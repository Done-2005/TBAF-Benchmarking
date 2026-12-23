#!/usr/bin/env python3
"""Regression tests for the D-entry remediation tools.

Run:  py -3 -m unittest -v tests.test_remediation
from the d_entry_remediation_001 directory (or use run_tests.ps1).

These tests re-run the analysis tools against the frozen Stage D artifacts and
assert the properties the remediation relies on. They do not train or modify
anything.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMED = HERE.parent
EVIDENCE = REMED.parents[1]  # .../evidence
STAGE_D = EVIDENCE / "phase9" / "stage_d"
CONFIG = EVIDENCE / "phase9" / "stage_d_completion" / "configs" / "model_benchmark_config.json"
TOOLS = REMED / "tools"


def run_tool(script: str, *args: str) -> int:
    proc = subprocess.run(
        [sys.executable, str(TOOLS / script), *args],
        capture_output=True,
        text=True,
    )
    return proc.returncode


class TestAlignmentAudit(unittest.TestCase):
    def test_bpc_constructible_and_exact(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "align.json"
            rc = run_tool(
                "alignment_audit.py", "--stage-d", str(STAGE_D), "--out", str(out)
            )
            self.assertEqual(rc, 0, "alignment audit should report BPC constructible")
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(data["bpc_constructible"])
            self.assertTrue(data["common_denominator_source_chars_equal"])
            for name in ("nrtf", "rtf"):
                p = data["pipelines"][name]
                self.assertEqual(p["documents"], 360)
                self.assertEqual(p["documents_aligned_exactly"], 360, name)
                self.assertEqual(p["total_charged_chars"], p["total_source_chars"])
                self.assertTrue(p["alignment_feasible"], name)


class TestBudgetAnalysis(unittest.TestCase):
    def test_exposure_and_bpc_inversion(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "budget.json"
            rc = run_tool(
                "budget_analysis.py", "--stage-d", str(STAGE_D), "--steps", "300", "--out", str(out)
            )
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(data["sequence_passes_equal"])
            self.assertEqual(data["exposure"]["nrtf"]["sequences_seen_twice"], 49)
            self.assertAlmostEqual(
                data["rtf_over_nrtf_supervised_exposure_ratio"], 3.174129353233831, places=9
            )
            # The core demonstration: per-token ranking inverts under BPC.
            self.assertEqual(data["bpc_ordering_vs_per_token_ordering"]["per_token_lower_loss_pipeline"], "rtf")
            self.assertEqual(data["bpc_ordering_vs_per_token_ordering"]["lower_bpc_pipeline"], "nrtf")


class TestModelIdentity(unittest.TestCase):
    def test_param_count_and_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "model.json"
            rc = run_tool(
                "model_identity_verification.py",
                "--stage-d", str(STAGE_D), "--config", str(CONFIG), "--out", str(out),
            )
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["parameter_layout"]["total"], 4245)
            self.assertTrue(data["config"]["sha256_match"])
            for name in ("nrtf", "rtf"):
                ck = data["checkpoints"][name]
                self.assertTrue(ck["sha256_match"], name)
                self.assertTrue(ck["n_matches_layout"], name)
                self.assertEqual(ck["param_vector_len"], 4245)
                self.assertFalse(ck["has_optimizer_momentum"])
                self.assertFalse(ck["has_step_counter"])
                self.assertFalse(ck["has_rng_state"])
                self.assertFalse(ck["resumable"])
            for name in ("nrtf", "rtf"):
                self.assertTrue(data["seed_parameterization"][name]["hardcoded_init_seed_42"], name)


if __name__ == "__main__":
    unittest.main()
