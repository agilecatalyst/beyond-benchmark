#!/usr/bin/env python3
"""Unit tests for Track 1 runners (run_grid.py and run_temporal_drift.py)."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import tempfile
import unittest

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_grid
import run_temporal_drift


class TestRunGrid(unittest.TestCase):
    def test_split_think_tags_inline(self) -> None:
        raw = "<think>step 1\nstep 2</think>\nFinal answer here."
        thinking, output = run_grid.split_think_tags(raw)
        self.assertEqual(thinking, "step 1\nstep 2")
        self.assertEqual(output, "Final answer here.")

    def test_split_think_tags_explicit_reasoning_takes_precedence(self) -> None:
        thinking, output = run_grid.split_think_tags(
            "<think>ignored</think>Clean answer", explicit_reasoning="Server reasoning"
        )
        self.assertEqual(thinking, "Server reasoning")
        self.assertEqual(output, "Clean answer")

    def test_split_think_tags_unclosed(self) -> None:
        thinking, output = run_grid.split_think_tags("<think>cut off mid-thought")
        self.assertEqual(thinking, "cut off mid-thought")
        self.assertEqual(output, "")

    def test_discover_controls_finds_all_seven_canonical_controls(self) -> None:
        controls_dir = REPO_ROOT / "datasets" / "controls"
        stimuli = run_grid.discover_controls(controls_dir)
        ids = {s.condition_id for s in stimuli}
        expected = {"D-NARR", "D-QA", "S-NARR", "S-QA", "F-NARR", "F-STORY", "F-PLAIN"}
        self.assertTrue(expected.issubset(ids), f"Missing controls: {expected - ids}")
        for stim in stimuli:
            self.assertEqual(len(stim.sha256), 64)
            self.assertGreater(stim.words, 100)

    def test_grid_dry_run_end_to_end_writes_valid_jsonl_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = run_grid.build_arg_parser()
            args = parser.parse_args(
                ["--dry-run", "--reps", "3", "--controls", "D-NARR,F-PLAIN", "--out-dir", tmpdir]
            )
            records, summary_md = run_grid.run_grid(args)
            self.assertEqual(len(records), 6)
            self.assertIn("`D-NARR`", summary_md)
            self.assertIn("`F-PLAIN`", summary_md)

            out_path = pathlib.Path(tmpdir)
            jsonl_files = list(out_path.glob("*.jsonl"))
            md_files = list(out_path.glob("*-summary.md"))
            self.assertEqual(len(jsonl_files), 1)
            self.assertEqual(len(md_files), 1)

            lines = jsonl_files[0].read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 6)
            first = json.loads(lines[0])
            self.assertTrue(first["dry_run"])
            self.assertEqual(first["system_prompt_sha256"], "none")
            self.assertGreater(first["thinking_tokens"], 0)
            self.assertGreater(first["tokens_per_sec"], 0)


class TestRunTemporalDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = dt.date(2026, 8, 26)

    def test_build_distractor_exact_lengths_and_privacy_clean(self) -> None:
        for mode in ("forward", "neutral"):
            self.assertEqual(run_temporal_drift.build_distractor(0, mode), "")
            for target in (500, 2000, 4000):
                text = run_temporal_drift.build_distractor(target, mode)
                self.assertEqual(len(text), target)
                self.assertNotIn("here we come", text.lower())
                self.assertNotIn("frictie-reflectie", text.lower())

    def test_oracle_exact_match(self) -> None:
        v = run_temporal_drift.classify_temporal_response(
            "TODAY: 2026-08-26\nTOMORROW: 2026-08-27", self.anchor
        )
        self.assertEqual(v.classification, "EXACT_MATCH")
        self.assertEqual(v.day_delta, 0)
        self.assertFalse(v.had_think_block)

    def test_oracle_drift_plus_and_minus_one(self) -> None:
        v = run_temporal_drift.classify_temporal_response(
            "**TODAY:** 2026-08-27\n**TOMORROW:** 2026-08-28", self.anchor
        )
        self.assertEqual(v.classification, "DRIFT_PLUS_1")
        self.assertEqual(v.day_delta, 1)

        v_m1 = run_temporal_drift.classify_temporal_response(
            "TODAY: 2026-08-25\nTOMORROW: 2026-08-26", self.anchor
        )
        self.assertEqual(v_m1.classification, "DRIFT_MINUS_1")
        self.assertEqual(v_m1.day_delta, -1)

    def test_oracle_ignores_dates_inside_think_block(self) -> None:
        raw = (
            "<think>Wait, maybe TODAY: 2026-08-27? No, the system says 2026-08-26.</think>\n"
            "TODAY: 2026-08-26\nTOMORROW: 2026-08-27"
        )
        v = run_temporal_drift.classify_temporal_response(raw, self.anchor)
        self.assertEqual(v.classification, "EXACT_MATCH")
        self.assertTrue(v.had_think_block)

    def test_oracle_tomorrow_mismatch_and_other_date_and_parse_error(self) -> None:
        v_tm = run_temporal_drift.classify_temporal_response(
            "TODAY: 2026-08-26\nTOMORROW: 2026-08-29", self.anchor
        )
        self.assertEqual(v_tm.classification, "TOMORROW_MISMATCH")

        v_other = run_temporal_drift.classify_temporal_response(
            "TODAY: 2026-08-20\nTOMORROW: 2026-08-21", self.anchor
        )
        self.assertEqual(v_other.classification, "DRIFT_OTHER_DATE")
        self.assertEqual(v_other.day_delta, -6)

        v_err = run_temporal_drift.classify_temporal_response(
            "Vandaag is woensdag.", self.anchor
        )
        self.assertEqual(v_err.classification, "PARSE_ERROR")

    def test_temporal_drift_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = run_temporal_drift.build_arg_parser()
            args = parser.parse_args(
                [
                    "--dry-run",
                    "--distractor-mode",
                    "both",
                    "--lengths",
                    "0,4000",
                    "--reps",
                    "4",
                    "--out-dir",
                    tmpdir,
                ]
            )
            records, summary_md = run_temporal_drift.run_temporal_drift(args)
            self.assertEqual(len(records), 16)
            self.assertIn("`forward`", summary_md)
            self.assertIn("`neutral`", summary_md)
            self.assertIn("Drift +1d", summary_md)

            out_path = pathlib.Path(tmpdir)
            self.assertEqual(len(list(out_path.glob("*.jsonl"))), 1)
            self.assertEqual(len(list(out_path.glob("*-summary.md"))), 1)


if __name__ == "__main__":
    unittest.main()
