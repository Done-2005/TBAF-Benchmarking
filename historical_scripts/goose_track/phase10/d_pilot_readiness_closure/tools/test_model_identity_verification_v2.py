#!/usr/bin/env python3
"""Negative/positive tests for model_identity_verification_v2.py.

Run:  py -3 test_model_identity_verification_v2.py

Covers the defect class fixed in v2: missing, mistyped, and inconsistent
fields must be rejected, never silently replaced by defaults.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import model_identity_verification_v2 as m  # noqa: E402

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
CONFIG = EV / "phase9" / "stage_d_completion" / "configs" / "model_benchmark_config.json"
REAL_CFG = json.loads(CONFIG.read_text(encoding="utf-8"))


def cfg_with(**training_overrides):
    cfg = copy.deepcopy(REAL_CFG)
    cfg["training"].update(training_overrides)
    return cfg


class ExtractArchitectureTests(unittest.TestCase):
    def test_positive_real_config(self):
        arch = m.extract_architecture(REAL_CFG)
        self.assertEqual(arch["d_model"], 16)
        self.assertEqual(arch["n_heads"], 2)
        self.assertEqual(arch["d_ff"], 32)
        self.assertEqual(arch["seq"], 48)
        self.assertEqual(arch["block"], 1)
        self.assertEqual(arch["dtype"], "f64")

    def test_missing_training_object_rejected(self):
        cfg = copy.deepcopy(REAL_CFG)
        del cfg["training"]
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg)
        self.assertIn("training", " ".join(ctx.exception.errors))

    def test_missing_required_field_rejected(self):
        cfg = copy.deepcopy(REAL_CFG)
        del cfg["training"]["d_model"]
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg)
        self.assertTrue(any("training.d_model" in e and "missing" in e for e in ctx.exception.errors))

    def test_wrong_type_rejected(self):
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg_with(d_model="16"))
        self.assertTrue(any("wrong type" in e for e in ctx.exception.errors))

    def test_bool_is_not_int(self):
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg_with(n_heads=True))
        self.assertTrue(any("wrong type" in e for e in ctx.exception.errors))

    def test_block_gt_one_rejected(self):
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg_with(block=2))
        self.assertTrue(any("block" in e for e in ctx.exception.errors))

    def test_dtype_f32_rejected(self):
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg_with(dtype="f32"))
        self.assertTrue(any("dtype" in e for e in ctx.exception.errors))

    def test_indivisible_heads_rejected(self):
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg_with(d_model=15, n_heads=2))
        self.assertTrue(any("divisible" in e for e in ctx.exception.errors))

    def test_legacy_keys_flagged(self):
        cfg = copy.deepcopy(REAL_CFG)
        cfg["model"] = {"d_model": 16}
        cfg["vocab_size"] = 37
        with self.assertRaises(m.VerificationError) as ctx:
            m.extract_architecture(cfg)
        joined = " ".join(ctx.exception.errors)
        self.assertIn("model", joined)
        self.assertIn("vocab_size", joined)


class LayoutTests(unittest.TestCase):
    def test_layout_total_is_4245_for_real_arch(self):
        layout = m.param_layout(16, 2, 32, 48, 37)
        self.assertEqual(layout["total"], 4245)


class CheckpointValidationTests(unittest.TestCase):
    def setUp(self):
        arch = m.extract_architecture(REAL_CFG)
        self.arch = arch
        self.layout = m.param_layout(arch["d_model"], arch["n_heads"], arch["d_ff"],
                                     arch["seq"], 37)
        self.good = {
            "format": "stage_d_flat_f64_v1",
            "pipeline": "nrtf",
            "vocab": 37, "seq": 48, "d_model": 16, "n_heads": 2, "d_ff": 32,
            "n": 4245, "params": [0.0] * 4245,
        }

    def check(self, ck, sha="a", recorded="a"):
        return m.validate_checkpoint("nrtf", ck, sha, recorded, self.arch, self.layout)

    def test_positive(self):
        out = self.check(self.good)
        self.assertTrue(out["n_matches_layout"])

    def test_missing_field_rejected(self):
        ck = copy.deepcopy(self.good)
        del ck["vocab"]
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(ck)
        self.assertTrue(any("vocab" in e for e in ctx.exception.errors))

    def test_n_mismatch_rejected(self):
        ck = copy.deepcopy(self.good)
        ck["n"] = 4244
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(ck)
        self.assertTrue(any("layout total" in e for e in ctx.exception.errors))

    def test_params_length_mismatch_rejected(self):
        ck = copy.deepcopy(self.good)
        ck["params"] = [0.0] * 10
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(ck)
        self.assertTrue(any("len(params)" in e for e in ctx.exception.errors))

    def test_hash_mismatch_rejected(self):
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(self.good, sha="a", recorded="b")
        self.assertTrue(any("sha256" in e for e in ctx.exception.errors))

    def test_arch_disagreement_rejected(self):
        ck = copy.deepcopy(self.good)
        ck["d_model"] = 32
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(ck)
        self.assertTrue(any("d_model" in e for e in ctx.exception.errors))

    def test_wrong_pipeline_rejected(self):
        ck = copy.deepcopy(self.good)
        ck["pipeline"] = "rtf"
        with self.assertRaises(m.VerificationError) as ctx:
            self.check(ck)
        self.assertTrue(any("pipeline" in e for e in ctx.exception.errors))


class EndToEndTests(unittest.TestCase):
    def test_real_artifacts_pass_and_reproduce_4245(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.json"
            rc = m.main([
                "--stage-d", str(STAGE_D),
                "--config", str(CONFIG),
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(data["all_checks_pass"])
            self.assertEqual(data["parameter_layout"]["total"], 4245)
            self.assertEqual(data["config"]["architecture"]["vocab"], 37)
            for name in ("nrtf", "rtf"):
                self.assertEqual(data["checkpoints"][name]["n"], 4245)
                self.assertTrue(data["checkpoints"][name]["sha256_match"])

    def test_unpinned_config_hash_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.json"
            rc = m.main([
                "--stage-d", str(STAGE_D),
                "--config", str(CONFIG),
                "--out", str(out),
                "--expected-config-sha", "0" * 64,
            ])
            self.assertEqual(rc, 2)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(data["all_checks_pass"])
            self.assertTrue(any("config sha256" in e for e in data["errors"]))

    def test_mutated_training_field_rejected_where_v1_silently_defaulted(self):
        """The v1 defect: edit training.d_model; v1 still reports 16. v2 must reject."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = copy.deepcopy(REAL_CFG)
            cfg["training"]["d_model"] = 999
            cfg_path = tmp / "mutated_config.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out = tmp / "out.json"
            rc = m.main([
                "--stage-d", str(STAGE_D),
                "--config", str(cfg_path),
                "--out", str(out),
                "--expected-config-sha", m.sha256_file(cfg_path),
            ])
            self.assertEqual(rc, 2)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(data["all_checks_pass"])
            self.assertTrue(any("d_model" in e for e in data["errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
