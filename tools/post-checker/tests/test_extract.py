"""Parameter parsing against this checkout's real sources."""

from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from post_checker.extract import (  # noqa: E402
    FILES,
    ExtractError,
    load_catalog,
    parse_param_macros,
    parse_rust_items,
    verify_function,
)


REPO = Path(__file__).resolve().parents[3]


def _independent_default(text: str, name: str):
    """A second parser, used only by tests, so the catalog is not graded by itself."""
    match = re.search(
        rf"param!\(\s*{name}\s*,\s*[^,]+,\s*\"[^\"]+\"\s*,\s*([^)]*)\)",
        text,
    )
    if not match:
        raise AssertionError(f"independent parser missed {name}")
    raw = match.group(1).strip().replace("_", "")
    if raw in ("true", "false"):
        return raw == "true"
    if any(token in raw for token in (".", "e", "E")):
        return float(raw)
    return int(raw)


class ParseTests(unittest.TestCase):
    def test_ignores_commented_macros_and_reads_literals(self):
        text = """
        // param!(FakeWeight, f64, "nope", 99.0);
        param!(
            FavoriteWeight,
            f64,
            "rust_home_mixer_favorite_weight",
            0.708
        );
        param!(ReportWeight, f64, "rust_home_mixer_report_weight", -234.0);
        param!(EnableAuthorDiversity, bool, "k", true);
        param!(MinVideoDurationMs, i32, "k", 10_000);
        /* param!(Hidden, f64, "k", 3.0); */
        pub const MAX_POST_AGE: u64 = 48 * 60 * 60;
        """
        params, consts = parse_rust_items(text, "<memory>")
        by_name = {item.name: item for item in params}
        self.assertNotIn("FakeWeight", by_name)
        self.assertNotIn("Hidden", by_name)
        self.assertEqual(by_name["FavoriteWeight"].value, 0.708)
        self.assertEqual(by_name["FavoriteWeight"].key, "rust_home_mixer_favorite_weight")
        self.assertEqual(by_name["ReportWeight"].value, -234.0)
        self.assertIs(by_name["EnableAuthorDiversity"].value, True)
        self.assertEqual(by_name["MinVideoDurationMs"].value, 10000)
        self.assertEqual(consts[0].value, 172800)

    def test_formula_verifier_rejects_drift(self):
        source = """
        pub fn diversity_multiplier(decay_factor: f64, floor: f64, exponent: f64) -> f64 {
            decay_factor + floor
        }
        """
        with self.assertRaises(ExtractError):
            verify_function(
                source,
                "diversity_multiplier",
                "(1.0 - floor) * decay_factor.powf(exponent) + floor",
            )

    def test_missing_checkout_fails(self):
        with self.assertRaises(ExtractError):
            load_catalog(Path("/tmp/post-checker-missing-repo"))


class LiveRepoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(REPO)
        cls.vm = (REPO / FILES["vm_params"]).read_text(encoding="utf-8")
        cls.hm = (REPO / FILES["hm_params"]).read_text(encoding="utf-8")

    def test_weights_match_an_independent_read_of_the_files(self):
        expected = {
            "FavoriteWeight": 0.708,
            "ReplyWeight": 5.0,
            "QuoteWeight": 7.0,
            "ShareViaCopyLinkWeight": 20.0,
            "ShareViaDmWeight": 5.0,
            "FollowAuthorWeight": 4.0,
            "ShareWeight": 2.118,
            "RetweetWeight": 1.0,
            "FavoriteWeight_hm_only": None,
            "ClickWeight": 0.274,
            "OpenLinkWeight": 0.2,
            "DwellWeight": 0.05,
            "ContDwellTimeWeight": 0.0075,
            "ContClickDwellTimeWeight": 0.385,
            "PhotoExpandWeight": 0.05,
            "PostVideoWeight": 25.0,
            "VqvWeight": 0.0,
            "CompletionWeight": 0.0,
            "VideoContinuationWeight": 0.005,
            "ProfileVisitSecsWeight": 0.01,
            "NotInterestedWeight": -61.8,
            "MuteAuthorWeight": -58.8,
            "BlockAuthorWeight": -31.2,
            "ReportWeight": -234.0,
            "NotDwelledWeight": -0.02,
            "BidirectionalFollowReplyWeightBoost": 15.0,
            "BidirectionalFollowDwellWeightBoost": 0.0,
            "AuthorDiversityDecay": 0.5,
            "AuthorDiversityFloor": 0.25,
            "OonWeightFactor": 0.75,
            "MinVideoDurationMs": 10000,
            "CompletionMinVideoDurationMs": 30000,
        }
        for name, snapshot in expected.items():
            if name.endswith("_hm_only"):
                continue
            live = _independent_default(self.vm, name)
            self.assertEqual(live, snapshot, name)
            self.assertEqual(self.catalog.vm(name).value, live, name)
            self.assertIn(name, "\n".join(self.vm.splitlines()[self.catalog.vm(name).line - 1 :][:8]))

    def test_home_mixer_weights_that_exist_match_vm_ranker(self):
        for name in (
            "FavoriteWeight",
            "ReplyWeight",
            "QuoteWeight",
            "ReportWeight",
            "MinVideoDurationMs",
            "CompletionMinVideoDurationMs",
            "BidirectionalFollowReplyWeightBoost",
        ):
            self.assertEqual(
                self.catalog.hm(name).value,
                _independent_default(self.hm, name),
                name,
            )
            self.assertEqual(self.catalog.hm(name).value, self.catalog.vm(name).value, name)

    def test_video_continuation_is_vm_ranker_only(self):
        self.assertNotIn("param!(VideoContinuationWeight", self.hm)
        self.assertEqual(self.catalog.fallback["video_continuation"].value, 0.0)
        self.assertIn(
            "video_continuation: 0.0",
            (REPO / FILES["hm_value"]).read_text(encoding="utf-8"),
        )

    def test_filters_freshness_and_cold_start_defaults(self):
        age = self.catalog.const(FILES["hm_config"], "MAX_POST_AGE")
        self.assertEqual(age.value, 172800)
        self.assertIn("48 * 60 * 60", age.raw)
        thunder = self.catalog.clap[(FILES["thunder"], "post_retention_seconds")]
        self.assertEqual(thunder.value, 172800)
        self.assertEqual(
            self.catalog.const(FILES["candidates_util"], "MAX_FOLLOWERS_THRESHOLD").value,
            10000,
        )
        self.assertIs(self.catalog.hm("EnablePhoenixOonReplies").value, False)
        self.assertIs(self.catalog.vm("EnableOonRescoreForInNetworkRepliesRetweets").value, True)
        self.assertIs(self.catalog.vm("EnableAuthorDiversity").value, True)
        self.assertEqual(self.catalog.hm("ColdStartFollowerCap").value, 50000)
        self.assertEqual(self.catalog.hm("ColdStartMaxPostAgeSecs").value, 7200)
        self.assertEqual(self.catalog.hm("ColdStartImpressionThreshold").value, 200)
        self.assertEqual(self.catalog.hm("ColdStartSlotMin").value, 15)
        self.assertEqual(self.catalog.hm("ColdStartSlotMax").value, 16)
        self.assertEqual(self.catalog.hm("LowImpressionsMaxPositionRatio").value, 0.97)
        self.assertEqual(self.catalog.hm("ExcludeServedTweetIdsDuration").value, 10)
        self.assertIs(self.catalog.hm("VMRankerEnableFallback").value, False)
        self.assertIs(self.catalog.vm("NegativityDemotionEnabled").value, False)
        self.assertIs(self.catalog.vm("ContentDedupEnabled").value, True)
        self.assertIs(self.catalog.vm("ContentDedupUseMd5").value, True)
        self.assertEqual(self.catalog.vm("NewUserAgeThresholdSecs").value, 0)
        self.assertEqual(self.catalog.fallback["enable_author_diversity"].value, False)
        self.assertEqual(
            self.catalog.fallback["oon_rescore_in_network_replies_retweets"].value,
            False,
        )

    def test_diversity_formula_is_the_source_expression(self):
        formula = self.catalog.formula("diversity_multiplier")
        self.assertIn("(1.0 - floor) * decay_factor.powf(exponent) + floor", formula.excerpt)
        body_line = (REPO / formula.path).read_text(encoding="utf-8").splitlines()[formula.line - 1]
        self.assertIn("fn diversity_multiplier", body_line)

    def test_visibility_rules_come_from_the_rule_files(self):
        reply = self.catalog.rules["DOWNRANK_SPAM_REPLY_UQF_DROP_UNSPECIFIED"]
        self.assertEqual(reply.audience, "NonFollowers")
        self.assertIn("DOWNRANK_SPAM_REPLY", reply.labels)
        self.assertIn("ViewerHasUqfEnabled", reply.when)
        spam = self.catalog.rules["ENGAGEMENT_SPAMMER_USER_LABEL_DROP_UNSPECIFIED"]
        self.assertEqual(spam.audience, "NonFollowers")
        self.assertEqual(spam.action, "drop_post")
        duplicate = self.catalog.rules["DUPLICATE_CONTENT_DROP_UNSPECIFIED"]
        self.assertEqual(duplicate.audience, "NonAuthors")
        text = (REPO / duplicate.path).read_text(encoding="utf-8")
        self.assertIn(duplicate.const, text.splitlines()[duplicate.line - 1])

    def test_sync_stamps_and_weight_comment(self):
        stamps = {item.path: item.value for item in self.catalog.sync.values()}
        self.assertEqual(
            stamps["vm-ranker/params.rs"],
            "2026-12-15T16:00:45Z",
        )
        self.assertEqual(stamps["vm-ranker/params.rs"], stamps["home-mixer/params/param.rs"])
        self.assertIn("do not multiply raw engagement counts", self.catalog.interpretation.value)
        self.assertEqual(self.catalog.posted_video_label.value, "ServerTweetPostVideo")

    def test_package_imports_are_stdlib_or_local(self):
        package = REPO / "tools" / "post-checker" / "post_checker"
        for path in package.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                for module in modules:
                    top = module.split(".", 1)[0]
                    if top == "post_checker":
                        continue
                    self.assertIn(top, sys.stdlib_module_names, f"{path.name} imports {module}")


if __name__ == "__main__":
    unittest.main()
