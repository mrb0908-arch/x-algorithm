"""CLI smoke tests against the live checkout."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
ENTRY = REPO / "tools" / "post-checker" / "post_checker.py"
EXAMPLE = REPO / "tools" / "post-checker" / "examples" / "batch.json"


def _run(args, stdin=""):
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        input=stdin,
        text=True,
        capture_output=True,
        cwd=REPO,
        check=False,
    )


class CliTests(unittest.TestCase):
    def test_show_params_json_points_at_source(self):
        proc = _run(["params", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        weights = {item["name"]: item for item in payload["groups"]["weights"]}
        favorite = weights["FavoriteWeight"]
        self.assertEqual(favorite["value"], 0.708)
        self.assertEqual(favorite["path"], "vm-ranker/params.rs")
        self.assertTrue((REPO / favorite["path"]).is_file())
        window = "\n".join(
            (REPO / favorite["path"]).read_text(encoding="utf-8").splitlines()[favorite["line"] - 1 :][:8]
        )
        self.assertIn("FavoriteWeight", window)
        self.assertIn("0.708", window)
        self.assertEqual(payload["params_sync"]["vm-ranker/params.rs"]["value"], "2026-12-15T16:00:45Z")

    def test_show_params_flag_is_human_readable(self):
        proc = _run(["--show-params"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OonWeightFactor = 0.75", proc.stdout)
        self.assertIn("vm-ranker/params.rs", proc.stdout)
        self.assertIn("AuthorDiversityDecay = 0.5", proc.stdout)

    def test_reply_json_and_fail_on_drop(self):
        proc = _run(
            [
                "check",
                "--json",
                "--fail-on-drop",
                "--text",
                "Worth saying under the original.",
                "--post-type",
                "reply",
                "--author-followers",
                "1000",
            ]
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        draft = json.loads(proc.stdout)["drafts"][0]
        self.assertEqual(draft["audiences"]["non_followers"]["distribution"], "dropped")
        self.assertIn("OONRetweetReplyFilter", draft["verdict"])

    def test_original_fail_on_drop_stays_zero(self):
        proc = _run(
            [
                "--json",
                "--fail-on-drop",
                "--text",
                "An original with enough of a thought to finish reading.",
                "--post-type",
                "original",
                "--author-followers",
                "1000",
            ]
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        draft = json.loads(proc.stdout)["drafts"][0]
        self.assertNotEqual(draft["audiences"]["followers"]["distribution"], "dropped")

    def test_batch_file_and_stdin_text(self):
        proc = _run(["check", "--batch", str(EXAMPLE), "--json", "--no-heuristics"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["batch"]["count"], 3)
        by_id = {draft["id"]: draft for draft in payload["drafts"]}
        self.assertEqual(by_id["reply-desk"]["audiences"]["non_followers"]["distribution"], "dropped")
        self.assertEqual(by_id["clip"]["video"]["duration_ms"], 19648)
        self.assertEqual(by_id["reply-desk"]["author_diversity"]["k"], 1)

        piped = _run(["--post-type", "quote", "--author-followers", "10"], stdin="A quote from stdin.")
        self.assertEqual(piped.returncode, 0, piped.stderr)
        self.assertIn("[draft-1] quote", piped.stdout)

    def test_empty_stdin_fails(self):
        proc = _run(["check"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("provide", proc.stderr)

    def test_version(self):
        proc = _run(["--version"])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("post-checker", proc.stdout)


if __name__ == "__main__":
    unittest.main()
