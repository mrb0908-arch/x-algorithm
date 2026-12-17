"""Draft and batch verdicts, including the edges of the extracted gates."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from post_checker.check import (  # noqa: E402
    age_verdict,
    check_batch,
    cold_start_status,
    diversity_factor,
    oon_filter_verdict,
    parse_drafts,
    reply_term_weight,
    video_gates,
)
from post_checker.extract import FILES, load_catalog  # noqa: E402
from post_checker.heuristics import SHORT_TEXT_CHARS, lint_text  # noqa: E402


REPO = Path(__file__).resolve().parents[3]


class PureRuleTests(unittest.TestCase):
    def test_diversity_formula_matches_the_worked_examples(self):
        # (1 - 0.25) * 0.5^k + 0.25
        self.assertEqual(diversity_factor(0.5, 0.25, 0, True), 1.0)
        self.assertEqual(diversity_factor(0.5, 0.25, 1, True), 0.625)
        self.assertEqual(diversity_factor(0.5, 0.25, 2, True), 0.4375)
        self.assertEqual(diversity_factor(0.5, 0.25, 3, True), 0.34375)
        self.assertEqual(diversity_factor(0.5, 0.25, 3, False), 1.0)

    def test_oon_filter_matrix(self):
        kept = dict(
            allow_phoenix_oon_replies=False,
            root_only=False,
            replies_to_root=None,
            is_phoenix_retrieval=None,
            parent_missing=False,
        )
        self.assertEqual(
            oon_filter_verdict(in_network=False, post_type="reply", **kept)["verdict"],
            "drop",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=True, post_type="reply", **kept)["verdict"],
            "keep",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=False, post_type="repost", **kept)["verdict"],
            "drop",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=True, post_type="repost", **kept)["verdict"],
            "keep",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=False, post_type="original", **kept)["verdict"],
            "keep",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=False, post_type="quote", **kept)["verdict"],
            "keep",
        )
        self.assertEqual(
            oon_filter_verdict(
                in_network=True, post_type="reply", parent_missing=True, **{k: v for k, v in kept.items() if k != "parent_missing"}
            )["verdict"],
            "drop",
        )
        self.assertEqual(
            oon_filter_verdict(in_network=None, post_type="repost", **kept)["verdict"],
            "keep",
        )
        allowed = oon_filter_verdict(
            in_network=False,
            post_type="reply",
            parent_missing=False,
            allow_phoenix_oon_replies=True,
            root_only=False,
            replies_to_root=None,
            is_phoenix_retrieval=True,
        )
        self.assertEqual(allowed["verdict"], "keep")
        blocked = oon_filter_verdict(
            in_network=False,
            post_type="reply",
            parent_missing=False,
            allow_phoenix_oon_replies=True,
            root_only=True,
            replies_to_root=False,
            is_phoenix_retrieval=True,
        )
        self.assertEqual(blocked["verdict"], "drop")
        unknown = oon_filter_verdict(
            in_network=False,
            post_type="reply",
            parent_missing=False,
            allow_phoenix_oon_replies=True,
            root_only=False,
            replies_to_root=None,
            is_phoenix_retrieval=None,
        )
        self.assertEqual(unknown["verdict"], "unknown")

    def test_reply_boost_requires_an_original_or_quote(self):
        original = reply_term_weight(base=5.0, boost=15.0, post_type="original", is_mutual_follow=True)
        reply = reply_term_weight(base=5.0, boost=15.0, post_type="reply", is_mutual_follow=True)
        self.assertEqual(original["applies"], 20.0)
        self.assertEqual(reply["applies"], 5.0)
        self.assertFalse(reply["shape_eligible"])


class LiveCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(REPO)

    def _one(self, **fields):
        result = check_batch(parse_drafts(fields), self.catalog)
        return result["drafts"][0]

    def test_original_quote_reply_and_repost_distribution(self):
        original = self._one(text="A finished original with enough words to read through the thought.", post_type="original", author_followers=12000)
        self.assertEqual(original["audiences"]["followers"]["distribution"], "kept")
        self.assertEqual(original["audiences"]["followers"]["combined_multiplier"], 1.0)
        self.assertEqual(original["audiences"]["non_followers"]["oon_multiplier"], 0.75)
        self.assertEqual(original["audiences"]["non_followers"]["distribution"], "discounted")
        self.assertEqual(original["cold_start"]["status"], "eligible_pending_runtime")

        quote = self._one(text="A quote that can stand without the parent timeline.", post_type="quote", author_followers=12000)
        self.assertEqual(quote["audiences"]["followers"]["oon_multiplier"], 1.0)
        self.assertEqual(quote["audiences"]["non_followers"]["distribution"], "discounted")
        self.assertEqual(quote["cold_start"]["status"], "eligible_pending_runtime")

        reply = self._one(text="A reply.", post_type="reply", author_followers=12000)
        self.assertEqual(reply["audiences"]["non_followers"]["distribution"], "dropped")
        self.assertEqual(reply["audiences"]["followers"]["oon_multiplier"], 0.75)
        self.assertEqual(reply["audiences"]["followers"]["distribution"], "discounted")
        self.assertIn("oon_drop", [item["id"] for item in reply["recommendations"]])
        self.assertEqual(reply["cold_start"]["status"], "ineligible")

        repost = self._one(text="A repost.", post_type="repost", author_followers=12000)
        self.assertEqual(repost["audiences"]["non_followers"]["distribution"], "dropped")
        self.assertEqual(repost["audiences"]["followers"]["distribution"], "discounted")

    def test_missing_parent_drops_followers_too(self):
        draft = self._one(text="orphan", post_type="reply", parent_missing=True, author_followers=10)
        self.assertEqual(draft["audiences"]["followers"]["distribution"], "dropped")
        self.assertIn("missing_parent", [item["id"] for item in draft["recommendations"]])

    def test_age_and_cold_start_boundaries_use_extracted_limits(self):
        max_age = self.catalog.const(FILES["hm_config"], "MAX_POST_AGE").value
        cold_age = self.catalog.hm("ColdStartMaxPostAgeSecs").value
        cap = self.catalog.hm("ColdStartFollowerCap").value
        impressions = self.catalog.hm("ColdStartImpressionThreshold").value
        self.assertEqual(max_age, 172800)
        self.assertEqual(cold_age, 7200)
        self.assertEqual(age_verdict(max_age, max_age), "keep")
        self.assertEqual(age_verdict(max_age + 1, max_age), "drop")

        fresh = self._one(text="boundary", post_type="original", author_followers=cap, hours_since_post=2, home_impressions=impressions - 1)
        self.assertEqual(fresh["cold_start"]["status"], "eligible_pending_runtime")

        aged = self._one(text="boundary", post_type="original", author_followers=cap, age_seconds=cold_age + 1, home_impressions=0)
        self.assertEqual(aged["cold_start"]["status"], "ineligible")
        self.assertEqual(aged["audiences"]["followers"]["filters"][0]["verdict"], "keep")

        over_cap = self._one(text="boundary", post_type="original", author_followers=cap + 1, home_impressions=0, age_seconds=0)
        self.assertEqual(over_cap["cold_start"]["status"], "ineligible")

        saturated = self._one(text="boundary", post_type="original", author_followers=cap, home_impressions=impressions, age_seconds=0)
        self.assertEqual(saturated["cold_start"]["status"], "ineligible")

        expired = self._one(text="boundary", post_type="original", author_followers=100, age_seconds=max_age + 1)
        self.assertEqual(expired["audiences"]["followers"]["distribution"], "dropped")
        self.assertEqual(expired["audiences"]["non_followers"]["distribution"], "dropped")
        self.assertIn("age_drop", [item["id"] for item in expired["recommendations"]])

        exact = self._one(text="boundary", post_type="original", author_followers=100, hours_since_post=48)
        self.assertEqual(exact["audiences"]["followers"]["filters"][0]["verdict"], "keep")

        unknown = self._one(text="Need a follower count before calling this eligible.", post_type="original")
        self.assertEqual(unknown["cold_start"]["status"], "unknown")
        self.assertIn("cold_start_unknown_followers", [item["id"] for item in unknown["recommendations"]])

    def test_video_gates_are_strict_and_weights_stay_zero(self):
        min_ms = self.catalog.vm("MinVideoDurationMs").value
        completion_ms = self.catalog.vm("CompletionMinVideoDurationMs").value
        common = dict(
            min_video_duration_ms=min_ms,
            completion_min_video_duration_ms=completion_ms,
            vqv_weight=self.catalog.vm("VqvWeight").value,
            completion_weight=self.catalog.vm("CompletionWeight").value,
            video_continuation_weight=self.catalog.vm("VideoContinuationWeight").value,
            viewer_follower_gate=self.catalog.const(FILES["candidates_util"], "MAX_FOLLOWERS_THRESHOLD").value,
            viewer_followers=None,
        )
        self.assertFalse(video_gates(min_ms, **common)["vqv_length_eligible"])
        self.assertTrue(video_gates(min_ms + 1, **common)["vqv_length_eligible"])
        self.assertFalse(video_gates(completion_ms, **common)["completion_length_eligible"])
        self.assertTrue(video_gates(completion_ms + 1, **common)["completion_length_eligible"])
        self.assertFalse(video_gates(min_ms + 1, **common)["vqv_term_can_score"])
        self.assertEqual(common["video_continuation_weight"], 0.005)

        draft = self._one(text="Hold the first second.", post_type="original", video_seconds=10, author_followers=100)
        self.assertEqual(draft["video"]["duration_ms"], 10000)
        self.assertFalse(draft["video"]["vqv_length_eligible"])
        self.assertIn("video_gates", [item["id"] for item in draft["recommendations"]])

        longer = self._one(
            text="Hold the first second, then give the viewer a reason to stay.",
            post_type="original",
            video_seconds=19.648,
            author_followers=100,
        )
        self.assertEqual(longer["video"]["duration_ms"], 19648)
        self.assertTrue(longer["video"]["vqv_length_eligible"])
        self.assertFalse(longer["video"]["completion_length_eligible"])

    def test_batch_diversity_dedup_and_conversation(self):
        drafts = parse_drafts(
            [
                {"id": "a", "text": "First original that can stand alone in the feed.", "post_type": "original", "author_followers": 1000, "media_id": "m1"},
                {"id": "b", "text": "Second original that can stand alone in the feed.", "post_type": "original", "author_followers": 1000, "media_id": "m1", "media_md5": "abc"},
                {"id": "c", "text": "Second original that can stand alone in the feed.", "post_type": "original", "author_followers": 1000, "media_md5": "abc", "conversation_id": "t", "recent_post_count_in_window": 3},
                {"id": "d", "text": "A reply in the same conversation as nothing else yet.", "post_type": "reply", "conversation_id": "t", "author_followers": 1000},
            ]
        )
        result = check_batch(drafts, self.catalog, heuristics=False)
        factors = [draft["author_diversity"]["factor"] for draft in result["drafts"]]
        self.assertEqual(factors[0], 1.0)
        self.assertEqual(factors[1], 0.625)
        self.assertEqual(factors[2], diversity_factor(0.5, 0.25, 3, True))
        self.assertEqual(result["drafts"][3]["author_diversity"]["k"], 3)
        ids = [item["id"] for item in result["drafts"][1]["recommendations"]]
        self.assertIn("content_dedup_media", ids)
        self.assertIn("duplicate_text", [item["id"] for item in result["drafts"][2]["recommendations"]])
        self.assertIn("content_dedup_md5", [item["id"] for item in result["drafts"][2]["recommendations"]])
        self.assertIn("conversation_dedup", [item["id"] for item in result["drafts"][3]["recommendations"]])
        self.assertTrue(result["batch"]["content_dedup"])

    def test_explicit_k_does_not_rewrite_neighbors(self):
        drafts = parse_drafts(
            [
                {"id": "a", "text": "one", "recent_post_count_in_window": 4},
                {"id": "b", "text": "two"},
            ]
        )
        result = check_batch(drafts, self.catalog, heuristics=False)
        self.assertEqual(result["drafts"][0]["author_diversity"]["k"], 4)
        self.assertEqual(result["drafts"][1]["author_diversity"]["k"], 1)

    def test_heuristics_are_labeled_and_do_not_flag_ordinary_prose(self):
        ordinary = lint_text(
            "I like the paper and I will retweet the method once I have read it.",
            "original",
            False,
        )
        self.assertEqual(ordinary, [])
        bait = self._one(text="please like and retweet this", post_type="reply", author_followers=10)
        flags = [item["id"] for item in bait["text_flags"]]
        self.assertIn("bait:like_and_retweet", flags)
        self.assertTrue(all(item["origin"] == "checker_heuristic" for item in bait["text_flags"]))
        short = "x" * (SHORT_TEXT_CHARS - 1)
        self.assertTrue(any(item["id"] == "short_text" for item in lint_text(short, "original", False)))
        self.assertFalse(any(item["id"] == "short_text" for item in lint_text(short, "reply", False)))

    def test_link_inference_and_mutual_reply_correction(self):
        linked = self._one(text="Notes https://example.com/post", post_type="original", author_followers=10)
        self.assertTrue(linked["assumptions"])
        self.assertTrue(any("URL" in item for item in linked["assumptions"]))
        self.assertIn("external_link", [item["id"] for item in linked["recommendations"]])
        reply = self._one(text="happy to compare notes", post_type="reply", is_mutual_follow=True, author_followers=10)
        self.assertEqual(reply["reply_term_weight"]["applies"], 5.0)
        self.assertIn("mutual_boost_not_on_replies", [item["id"] for item in reply["recommendations"]])
        original = self._one(
            text="A mutual can answer this original in the feed.",
            post_type="original",
            is_mutual_follow=True,
            author_followers=10,
        )
        self.assertEqual(original["reply_term_weight"]["applies"], 20.0)

    def test_reply_labels_are_not_attached_to_originals(self):
        original = self._one(text="An original post with plenty of text for a dwell.", post_type="original", author_followers=10)
        consts = {item["const"] for item in original["visibility_watch"]}
        self.assertIn("ENGAGEMENT_SPAMMER_USER_LABEL_DROP_UNSPECIFIED", consts)
        self.assertIn("DOWNRANK_SPAM_REPLY_USER_LABEL_DROP_UNSPECIFIED", consts)
        self.assertNotIn("DOWNRANK_SPAM_REPLY_UQF_DROP_UNSPECIFIED", consts)
        reply = self._one(text="A reply.", post_type="reply", author_followers=10)
        reply_consts = {item["const"] for item in reply["visibility_watch"]}
        self.assertIn("DOWNRANK_SPAM_REPLY_UQF_DROP_UNSPECIFIED", reply_consts)
        self.assertIn("RISKY_HIGH_VIZ_REPLY_OON_DROP_UNSPECIFIED", reply_consts)

    def test_live_diversity_uses_extracted_decay_and_floor(self):
        decay = self.catalog.vm("AuthorDiversityDecay").value
        floor = self.catalog.vm("AuthorDiversityFloor").value
        self.assertEqual(decay, 0.5)
        self.assertEqual(floor, 0.25)
        draft = self._one(text="nth", post_type="original", recent_post_count_in_window=2, author_followers=10)
        self.assertEqual(draft["author_diversity"]["factor"], diversity_factor(decay, floor, 2, True))


class ColdStartDirectTests(unittest.TestCase):
    def test_status_names_the_failed_gate(self):
        common = dict(
            enabled=True,
            post_type="original",
            author_followers=50000,
            follower_cap=50000,
            age_seconds=7200,
            max_age_seconds=7200,
            home_impressions=199,
            impression_threshold=200,
            position_ratio=0.97,
            slot_min=15,
            slot_max=16,
            thompson=True,
            ts_top_k=2,
            viewer_control=False,
            viewer_treatment=False,
        )
        self.assertEqual(cold_start_status(**common)["status"], "eligible_pending_runtime")
        self.assertEqual(cold_start_status(**{**common, "age_seconds": 7201})["status"], "ineligible")
        self.assertEqual(cold_start_status(**{**common, "author_followers": None})["status"], "unknown")
        self.assertEqual(cold_start_status(**{**common, "post_type": "reply"})["status"], "ineligible")
        self.assertEqual(cold_start_status(**common)["viewer_arm"], "holdout")


if __name__ == "__main__":
    unittest.main()
