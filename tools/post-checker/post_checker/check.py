"""Apply extracted For You rules to drafts.

Pure helpers mirror the control flow that `extract.py` has already verified
against the current source. Callers pass the numbers from the catalog, so a
default that moves in an upstream sync moves the verdict with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from post_checker.extract import FILES, REPLY_LABELS, VISIBILITY_RULES, Catalog
from post_checker.heuristics import find_url, lint_text, text_without_urls


class CheckError(Exception):
    """The draft input could not be checked."""


POST_TYPES = ("original", "reply", "quote", "repost")
_TYPE_ALIASES = {
    "original": "original",
    "post": "original",
    "tweet": "original",
    "reply": "reply",
    "quote": "quote",
    "repost": "repost",
    "retweet": "repost",
}


@dataclass
class Draft:
    id: str
    text: str
    post_type: str
    video_duration_ms: int | None
    has_video: bool
    has_image: bool
    has_external_link: bool
    is_mutual_follow: bool | None
    recent_post_count_in_window: int | None
    author_followers: int | None
    age_seconds: int
    age_assumed: bool
    home_impressions: int
    impressions_assumed: bool
    author_id: str
    conversation_id: str | None
    media_id: str | None
    media_md5: str | None
    quoted_post_id: str | None
    parent_missing: bool
    replies_to_root: bool | None
    is_phoenix_retrieval: bool | None
    post_type_assumed: bool
    link_inferred: bool
    assumptions: list[str] = field(default_factory=list)
    k: int = 0


def diversity_factor(decay: float, floor: float, k: int, enabled: bool) -> float:
    """`(1 - floor) * decay^k + floor` from `diversity_multiplier`."""
    if k < 0:
        raise CheckError("author-diversity exponent k cannot be negative")
    if not enabled:
        return 1.0
    return (1.0 - floor) * (decay**k) + floor


def oon_applies(post_type: str, in_network: bool | None, rescore_in_network_replies: bool) -> bool:
    """Mirror `oon_applies` in `xai-value-model/scoring.rs`."""
    is_reply = post_type == "reply"
    is_retweet = post_type == "repost"
    if in_network is False:
        return True
    if in_network is True:
        return rescore_in_network_replies and (is_reply or is_retweet)
    return False


def oon_filter_verdict(
    *,
    in_network: bool | None,
    post_type: str,
    parent_missing: bool,
    allow_phoenix_oon_replies: bool,
    root_only: bool,
    replies_to_root: bool | None,
    is_phoenix_retrieval: bool | None,
) -> dict:
    """Mirror `OONRetweetReplyFilter`.

    A kept candidate is one that fails the drop predicate. OON replies are
    dropped unless Phoenix OON replies are enabled and the candidate is a
    Phoenix home retrieval (and a root reply, when that limit is on).
    """
    is_reply = post_type == "reply"
    is_retweet = post_type == "repost"
    if is_reply and parent_missing:
        return {
            "verdict": "drop",
            "reason": "reply whose parent is missing (ancestors empty)",
        }
    if not is_reply:
        reply_dropped = False
        uncertain = False
    elif not allow_phoenix_oon_replies:
        reply_dropped = True
        uncertain = False
    else:
        if is_phoenix_retrieval is None or (root_only and replies_to_root is None):
            return {
                "verdict": "unknown",
                "reason": (
                    "EnablePhoenixOonReplies is true, and keeping an out-of-network "
                    "reply also depends on Phoenix home retrieval"
                    + (" and a root reply" if root_only else "")
                    + ", which this draft does not specify"
                ),
            }
        allowed = is_phoenix_retrieval and (not root_only or replies_to_root is True)
        reply_dropped = not allowed
        uncertain = False
    if in_network is False and (is_retweet or reply_dropped):
        kind = "repost" if is_retweet else "reply"
        return {
            "verdict": "drop",
            "reason": f"out-of-network {kind}",
            "uncertain": uncertain,
        }
    return {"verdict": "keep", "reason": "filter predicate does not drop this audience"}


def age_verdict(age_seconds: int, max_age_seconds: int) -> str:
    """`AgeFilter` keeps a post when `age <= max_age`."""
    if age_seconds < 0:
        raise CheckError("age cannot be negative")
    return "keep" if age_seconds <= max_age_seconds else "drop"


def cold_start_base_shape(post_type: str) -> bool:
    """Originals and quotes pass; replies and reposts do not."""
    return post_type in ("original", "quote")


def cold_start_status(
    *,
    enabled: bool,
    post_type: str,
    author_followers: int | None,
    follower_cap: int,
    age_seconds: int,
    max_age_seconds: int,
    home_impressions: int | None,
    impression_threshold: int,
    position_ratio: float,
    slot_min: int,
    slot_max: int,
    thompson: bool,
    ts_top_k: int,
    viewer_control: bool,
    viewer_treatment: bool,
) -> dict:
    """Eligibility from `author_cold_start.rs`, plus the runtime gates it still applies."""
    reasons: list[dict] = []
    ineligible: list[str] = []
    unknown: list[str] = []

    if not enabled:
        ineligible.append("EnableViewerColdStart is false")
    else:
        reasons.append({"check": "enabled", "pass": True, "detail": "EnableViewerColdStart is true"})

    if cold_start_base_shape(post_type):
        reasons.append(
            {
                "check": "shape",
                "pass": True,
                "detail": "not a reply and not a repost",
            }
        )
    else:
        ineligible.append("cold_start_base_eligible requires no in-reply-to id and no repost id")

    if author_followers is None:
        unknown.append(f"author_followers omitted; ColdStartFollowerCap is {follower_cap}")
    elif author_followers <= follower_cap:
        reasons.append(
            {
                "check": "followers",
                "pass": True,
                "detail": f"author followers {author_followers} <= {follower_cap}",
            }
        )
    else:
        ineligible.append(f"author followers {author_followers} > ColdStartFollowerCap {follower_cap}")

    if age_seconds <= max_age_seconds:
        reasons.append(
            {
                "check": "age",
                "pass": True,
                "detail": f"age {age_seconds}s <= ColdStartMaxPostAgeSecs {max_age_seconds}",
            }
        )
    else:
        ineligible.append(f"age {age_seconds}s > ColdStartMaxPostAgeSecs {max_age_seconds}")

    if home_impressions is None:
        unknown.append(f"home_impressions omitted; threshold is {impression_threshold}")
    elif home_impressions < impression_threshold:
        reasons.append(
            {
                "check": "impressions",
                "pass": True,
                "detail": f"home impressions {home_impressions} < {impression_threshold}",
            }
        )
    else:
        ineligible.append(
            f"home impressions {home_impressions} >= ColdStartImpressionThreshold {impression_threshold}"
        )

    if viewer_treatment:
        arm = "treatment"
    elif viewer_control:
        arm = "control"
    else:
        arm = "holdout"
    runtime = [
        (
            "The post must already sit at a nonzero-score position below "
            f"floor({position_ratio} * nonzero_count) (LowImpressionsMaxPositionRatio)."
        ),
        "The viewer's understood languages must include the post language when the viewer has a text language set.",
        (
            f"One eligible post per non-topic request is lifted. The target rank index is the "
            f"half-open range ColdStartSlotMin {slot_min} .. ColdStartSlotMax {slot_max}, and only "
            "when that range fits inside the candidate list."
        ),
        (
            "Thompson sampling is on."
            if thompson
            else "Thompson sampling is off, so the highest eligible score is chosen."
        )
        + f" ColdStartTsTopK is {ts_top_k}.",
        (
            f"Default viewer arm is {arm}. Holdout keeps every author eligible; "
            "control and treatment only lift authors in that corpus."
        ),
        "Topic requests skip the cold-start lift.",
    ]
    if ineligible:
        status = "ineligible"
    elif unknown:
        status = "unknown"
    else:
        status = "eligible_pending_runtime"
    return {
        "status": status,
        "passed": reasons,
        "ineligible": ineligible,
        "unknown": unknown,
        "runtime": runtime,
        "viewer_arm": arm,
    }


def video_gates(
    duration_ms: int | None,
    *,
    min_video_duration_ms: int,
    completion_min_video_duration_ms: int,
    vqv_weight: float,
    completion_weight: float,
    video_continuation_weight: float,
    viewer_follower_gate: int,
    viewer_followers: int | None,
) -> dict:
    """Duration gates are strict `>` comparisons. Weights come from the catalog."""
    if duration_ms is None:
        return {"present": False}
    vqv_length = duration_ms > min_video_duration_ms
    completion_length = duration_ms > completion_min_video_duration_ms
    viewer_blocks_vqv = None
    if viewer_followers is not None:
        viewer_blocks_vqv = viewer_followers >= viewer_follower_gate
    return {
        "present": True,
        "duration_ms": duration_ms,
        "vqv_length_eligible": vqv_length,
        "completion_length_eligible": completion_length,
        "min_video_duration_ms": min_video_duration_ms,
        "completion_min_video_duration_ms": completion_min_video_duration_ms,
        "vqv_weight": vqv_weight,
        "completion_weight": completion_weight,
        "video_continuation_weight": video_continuation_weight,
        "vqv_term_can_score": vqv_length and vqv_weight != 0,
        "completion_term_can_score": completion_length and completion_weight != 0,
        "viewer_follower_gate": viewer_follower_gate,
        "viewer_blocks_home_mixer_vqv": viewer_blocks_vqv,
    }


def reply_term_weight(
    *,
    base: float,
    boost: float,
    post_type: str,
    is_mutual_follow: bool | None,
) -> dict:
    """`reply_weight_for` adds the boost only for a mutual's original or quote."""
    shape_ok = post_type in ("original", "quote")
    boost_available = boost != 0 and shape_ok
    mutual_weight = base + boost if boost_available else base
    if is_mutual_follow is True and boost_available:
        applies = mutual_weight
        reason = "mutual_follow_original_or_quote"
    elif is_mutual_follow is False or not boost_available:
        applies = base
        reason = "base"
    else:
        applies = None
        reason = "depends_on_viewer"
    return {
        "base": base,
        "boost": boost,
        "mutual_weight": mutual_weight,
        "applies": applies,
        "reason": reason,
        "shape_eligible": shape_ok,
    }


def class_factors_configured(*factors: float) -> bool:
    """`class_factors` treats a factor as set only when it is finite and >= 0."""
    return any(math.isfinite(factor) and factor >= 0 for factor in factors)


def check_batch(
    drafts: list[Draft],
    catalog: Catalog,
    *,
    heuristics: bool = True,
    viewer_followers: int | None = None,
) -> dict:
    _assign_diversity_exponents(drafts)
    rows = [
        _check_one(draft, catalog, heuristics=heuristics, viewer_followers=viewer_followers)
        for draft in drafts
    ]
    batch = _batch_notes(drafts, rows, catalog)
    for row, note_ids in zip(rows, batch["per_draft"]):
        row["recommendations"].extend(note_ids)
    return {
        "tool": "post-checker",
        "params_sync": {path: item.value for path, item in catalog.sync.items()},
        "scoring_path": _scoring_path(catalog),
        "weights_interpretation": catalog.interpretation.as_public(),
        "viewer_assumption": _viewer_assumption(catalog),
        "batch": {key: value for key, value in batch.items() if key != "per_draft"},
        "drafts": rows,
        "unevaluable": _unevaluable(catalog),
    }


def parse_drafts(payload: Any, index_offset: int = 1) -> list[Draft]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and "drafts" in payload:
        items = payload["drafts"]
        if not isinstance(items, list):
            raise CheckError("'drafts' must be a list")
    elif isinstance(payload, dict):
        items = [payload]
    else:
        raise CheckError("batch JSON must be a draft object, a list, or {\"drafts\": [...]}")
    if not items:
        raise CheckError("batch is empty")
    return [parse_draft(item, index_offset + i) for i, item in enumerate(items)]


def parse_draft(raw: Any, index: int) -> Draft:
    if isinstance(raw, str):
        raw = {"text": raw}
    if not isinstance(raw, dict):
        raise CheckError(f"draft {index} is not an object")
    assumptions: list[str] = []
    text = raw.get("text", "")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise CheckError(f"draft {index} field 'text' must be a string")

    if "post_type" in raw and raw["post_type"] is not None:
        post_type = _TYPE_ALIASES.get(str(raw["post_type"]).strip().lower())
        if post_type is None:
            raise CheckError(
                f"draft {index} post_type {raw['post_type']!r} is not one of "
                "original, reply, quote, repost"
            )
        post_type_assumed = False
    else:
        post_type = "original"
        post_type_assumed = True
        assumptions.append("post_type omitted; treated as original")

    video_ms, has_video = _video(raw, index)
    has_image = _optional_bool(raw, "has_image", index, default=False)
    if "has_external_link" in raw and raw["has_external_link"] is not None:
        has_external_link = _optional_bool(raw, "has_external_link", index, default=False)
        link_inferred = False
    else:
        has_external_link = find_url(text)
        link_inferred = has_external_link
        if link_inferred:
            assumptions.append("has_external_link inferred from a URL in the text")

    is_mutual = None
    if "is_mutual_follow" in raw and raw["is_mutual_follow"] is not None:
        is_mutual = _optional_bool(raw, "is_mutual_follow", index, default=False)

    recent = _optional_int(raw, "recent_post_count_in_window", index)
    followers = _optional_int(raw, "author_followers", index)
    if "age_seconds" in raw and raw["age_seconds"] is not None:
        age = _require_int(raw["age_seconds"], index, "age_seconds")
        age_assumed = False
    elif "hours_since_post" in raw and raw["hours_since_post"] is not None:
        age = _hours_to_seconds(raw["hours_since_post"], index)
        age_assumed = False
    else:
        age = 0
        age_assumed = True
        assumptions.append("hours_since_post omitted; age treated as 0 seconds (not yet posted)")

    if "home_impressions" in raw and raw["home_impressions"] is not None:
        impressions = _require_int(raw["home_impressions"], index, "home_impressions")
        impressions_assumed = False
    else:
        impressions = 0
        impressions_assumed = True
        assumptions.append("home_impressions omitted; treated as 0")

    for name, value in (
        ("age", age),
        ("home_impressions", impressions),
        ("author_followers", followers if followers is not None else 0),
        ("recent_post_count_in_window", recent if recent is not None else 0),
    ):
        if value < 0:
            raise CheckError(f"draft {index} field {name} cannot be negative")

    author = raw.get("author_id", "self")
    author_id = "self" if author is None else str(author)
    draft_id = str(raw["id"]) if raw.get("id") is not None else f"draft-{index}"
    return Draft(
        id=draft_id,
        text=text,
        post_type=post_type,
        video_duration_ms=video_ms,
        has_video=has_video,
        has_image=has_image,
        has_external_link=has_external_link,
        is_mutual_follow=is_mutual,
        recent_post_count_in_window=recent,
        author_followers=followers,
        age_seconds=age,
        age_assumed=age_assumed,
        home_impressions=impressions,
        impressions_assumed=impressions_assumed,
        author_id=author_id,
        conversation_id=_optional_str(raw.get("conversation_id")),
        media_id=_optional_str(raw.get("media_id")),
        media_md5=_optional_str(raw.get("media_md5")),
        quoted_post_id=_optional_str(raw.get("quoted_post_id")),
        parent_missing=_optional_bool(raw, "parent_missing", index, default=False),
        replies_to_root=_optional_bool_or_none(raw, "replies_to_root", index),
        is_phoenix_retrieval=_optional_bool_or_none(raw, "is_phoenix_retrieval", index),
        post_type_assumed=post_type_assumed,
        link_inferred=link_inferred,
        assumptions=assumptions,
    )


def _check_one(
    draft: Draft,
    catalog: Catalog,
    *,
    heuristics: bool,
    viewer_followers: int | None,
) -> dict:
    decay = float(catalog.number(catalog.vm("AuthorDiversityDecay")))
    floor = float(catalog.number(catalog.vm("AuthorDiversityFloor")))
    diversity_on = catalog.flag(catalog.vm("EnableAuthorDiversity"))
    factor = diversity_factor(decay, floor, draft.k, diversity_on)
    rescore = catalog.flag(catalog.vm("EnableOonRescoreForInNetworkRepliesRetweets"))
    oon_factor = float(catalog.number(catalog.vm("OonWeightFactor")))
    allow_oon_replies = catalog.flag(catalog.hm("EnablePhoenixOonReplies"))
    root_only = catalog.flag(catalog.hm("PhoenixOonRepliesRootOnly"))
    max_age = int(catalog.number(catalog.const(FILES["hm_config"], "MAX_POST_AGE")))
    thunder = int(catalog.clap[(FILES["thunder"], "post_retention_seconds")].value)

    age = age_verdict(draft.age_seconds, max_age)
    thunder_keeps = draft.age_seconds <= thunder
    audiences = {}
    for name, in_network in (("followers", True), ("non_followers", False)):
        applies = oon_applies(draft.post_type, in_network, rescore)
        multiplier = oon_factor if applies else 1.0
        oon = oon_filter_verdict(
            in_network=in_network,
            post_type=draft.post_type,
            parent_missing=draft.parent_missing,
            allow_phoenix_oon_replies=allow_oon_replies,
            root_only=root_only,
            replies_to_root=draft.replies_to_root,
            is_phoenix_retrieval=draft.is_phoenix_retrieval,
        )
        filters = [
            {
                "name": "AgeFilter",
                "verdict": age,
                "reason": f"age {draft.age_seconds}s {'<=' if age == 'keep' else '>'} {max_age}s",
                "source": _src(catalog.const(FILES["hm_config"], "MAX_POST_AGE")),
            }
        ]
        if name == "followers":
            filters.append(
                {
                    "name": "ThunderRetention",
                    "verdict": "keep" if thunder_keeps else "drop",
                    "reason": (
                        f"in-network store retention is {thunder}s "
                        f"({'holds' if thunder_keeps else 'does not hold'} this age)"
                    ),
                    "source": _src(catalog.clap[(FILES["thunder"], "post_retention_seconds")]),
                }
            )
        filters.append(
            {
                "name": "OONRetweetReplyFilter",
                "verdict": oon["verdict"],
                "reason": oon["reason"],
                "source": _src_formula(catalog, "oon_filter_network"),
            }
        )
        hard = [item["verdict"] for item in filters]
        if "drop" in hard:
            distribution = "dropped"
        elif "unknown" in hard:
            distribution = "unknown"
        elif multiplier < 1 or factor < 1:
            distribution = "discounted"
        else:
            distribution = "kept"
        audiences[name] = {
            "in_network": in_network,
            "oon_applies": applies,
            "oon_multiplier": multiplier,
            "author_diversity": factor,
            "combined_multiplier": factor * multiplier,
            "distribution": distribution,
            "filters": filters,
        }

    cold = cold_start_status(
        enabled=catalog.flag(catalog.hm("EnableViewerColdStart")),
        post_type=draft.post_type,
        author_followers=draft.author_followers,
        follower_cap=int(catalog.number(catalog.hm("ColdStartFollowerCap"))),
        age_seconds=draft.age_seconds,
        max_age_seconds=int(catalog.number(catalog.hm("ColdStartMaxPostAgeSecs"))),
        home_impressions=draft.home_impressions,
        impression_threshold=int(catalog.number(catalog.hm("ColdStartImpressionThreshold"))),
        position_ratio=float(catalog.number(catalog.hm("LowImpressionsMaxPositionRatio"))),
        slot_min=int(catalog.number(catalog.hm("ColdStartSlotMin"))),
        slot_max=int(catalog.number(catalog.hm("ColdStartSlotMax"))),
        thompson=catalog.flag(catalog.hm("EnableColdStartThompsonSampling")),
        ts_top_k=int(catalog.number(catalog.hm("ColdStartTsTopK"))),
        viewer_control=catalog.flag(catalog.hm("PhoenixMoeCodivertViewerIsControl")),
        viewer_treatment=catalog.flag(catalog.hm("PhoenixMoeCodivertViewerIsTreatment")),
    )
    video = video_gates(
        draft.video_duration_ms if draft.has_video else None,
        min_video_duration_ms=int(catalog.number(catalog.vm("MinVideoDurationMs"))),
        completion_min_video_duration_ms=int(
            catalog.number(catalog.vm("CompletionMinVideoDurationMs"))
        ),
        vqv_weight=float(catalog.number(catalog.vm("VqvWeight"))),
        completion_weight=float(catalog.number(catalog.vm("CompletionWeight"))),
        video_continuation_weight=float(catalog.number(catalog.vm("VideoContinuationWeight"))),
        viewer_follower_gate=int(
            catalog.number(catalog.const(FILES["candidates_util"], "MAX_FOLLOWERS_THRESHOLD"))
        ),
        viewer_followers=viewer_followers,
    )
    reply = reply_term_weight(
        base=float(catalog.number(catalog.vm("ReplyWeight"))),
        boost=float(catalog.number(catalog.vm("BidirectionalFollowReplyWeightBoost"))),
        post_type=draft.post_type,
        is_mutual_follow=draft.is_mutual_follow,
    )
    text_flags = lint_text(draft.text, draft.post_type, draft.has_video) if heuristics else []
    recommendations = _recommendations(
        draft,
        catalog,
        audiences,
        cold,
        video,
        reply,
        factor,
        text_flags,
    )
    return {
        "id": draft.id,
        "post_type": draft.post_type,
        "author_id": draft.author_id,
        "text": draft.text,
        "assumptions": list(draft.assumptions),
        "verdict": _verdict_line(audiences),
        "author_diversity": {
            "k": draft.k,
            "factor": factor,
            "decay": decay,
            "floor": floor,
            "enabled": diversity_on,
            "k_source": "recent_post_count_in_window"
            if draft.recent_post_count_in_window is not None
            else "earlier_batch_items",
            "source": _src(catalog.vm("AuthorDiversityDecay")),
            "formula": _src_formula(catalog, "diversity_multiplier"),
        },
        "reply_term_weight": {
            **reply,
            "source": _src_formula(catalog, "reply_weight_for"),
            "eligibility": _src_formula(catalog, "bidirectional_boost_eligible"),
        },
        "audiences": audiences,
        "cold_start": {
            **cold,
            "source": _src_formula(catalog, "cold_start_base_eligible"),
            "lift": _src_formula(catalog, "apply_cold_start_decisions"),
        },
        "video": {
            **video,
            "post_video_weight": float(catalog.number(catalog.vm("PostVideoWeight"))),
            "post_video_label": catalog.posted_video_label.as_public(),
            "dwell_weight": float(catalog.number(catalog.vm("DwellWeight"))),
            "cont_dwell_time_weight": float(catalog.number(catalog.vm("ContDwellTimeWeight"))),
            "cont_click_dwell_time_weight": float(
                catalog.number(catalog.vm("ContClickDwellTimeWeight"))
            ),
            "not_dwelled_weight": float(catalog.number(catalog.vm("NotDwelledWeight"))),
            "home_mixer_min_video_duration_ms": int(
                catalog.number(catalog.hm("MinVideoDurationMs"))
            ),
            "fallback_video_continuation": catalog.fallback["video_continuation"].as_public(),
            "primary_vqv_source": _src_formula(catalog, "from_rank_candidate_vqv"),
            "follower_gate_source": _src_formula(catalog, "vqv_eligible"),
        },
        "negative_signals": _negative(catalog),
        "visibility_watch": _visibility_watch(draft, catalog),
        "text_flags": text_flags,
        "signal_priority": _signal_priority(catalog),
        "recommendations": recommendations,
        "notes": _notes(catalog),
    }


def _recommendations(draft, catalog, audiences, cold, video, reply, factor, text_flags) -> list[dict]:
    recs: list[dict] = []
    non_followers = audiences["non_followers"]
    followers = audiences["followers"]

    if any(item["verdict"] == "drop" and item["name"] == "AgeFilter" for item in followers["filters"]):
        recs.append(
            _rec(
                "age_drop",
                "high",
                (
                    f"AgeFilter drops a post older than {catalog.const(FILES['hm_config'], 'MAX_POST_AGE').value} "
                    "seconds. This draft is past that cap, so For You will not rank it."
                ),
                catalog.const(FILES["hm_config"], "MAX_POST_AGE"),
            )
        )
    elif draft.post_type in ("reply", "repost") and non_followers["distribution"] == "dropped":
        kind = "reply" if draft.post_type == "reply" else "repost"
        recs.append(
            _rec(
                "oon_drop",
                "high",
                (
                    f"EnablePhoenixOonReplies is {str(catalog.hm('EnablePhoenixOonReplies').value).lower()}, "
                    f"so OONRetweetReplyFilter removes this {kind} for viewers who do not follow you. "
                    "Posting the same idea as an original, or as a quote that is not itself a reply, "
                    "keeps it in that distribution. Out-of-network originals and quotes then take "
                    f"OonWeightFactor {catalog.vm('OonWeightFactor').raw}. Followers still see this "
                    f"{kind} at multiplier {followers['oon_multiplier']} because "
                    "EnableOonRescoreForInNetworkRepliesRetweets is "
                    f"{str(catalog.vm('EnableOonRescoreForInNetworkRepliesRetweets').value).lower()}."
                ),
                catalog.hm("EnablePhoenixOonReplies"),
            )
        )
    elif followers["oon_applies"] and followers["oon_multiplier"] < 1:
        recs.append(
            _rec(
                "in_network_rescore",
                "medium",
                (
                    "Followers multiply this reply or repost by "
                    f"{followers['oon_multiplier']} "
                    "(EnableOonRescoreForInNetworkRepliesRetweets). An original or a quote from you "
                    "keeps multiplier 1 for those followers."
                ),
                catalog.vm("EnableOonRescoreForInNetworkRepliesRetweets"),
            )
        )

    if any(item["reason"].startswith("reply whose parent") for item in followers["filters"]):
        recs.append(
            _rec(
                "missing_parent",
                "high",
                "OONRetweetReplyFilter drops a reply whose parent is missing, including for followers. "
                "Send it only when the parent post is still available.",
                catalog.formula("oon_filter_ancestors"),
            )
        )

    if diversity_on_discount(factor):
        recs.append(
            _rec(
                "author_diversity",
                "medium",
                (
                    f"Author diversity multiplies this draft by {_fmt_mult(factor)} while {draft.k} other "
                    f"post{'s' if draft.k != 1 else ''} from you rank above it "
                    f"(decay {catalog.vm('AuthorDiversityDecay').raw}, floor "
                    f"{catalog.vm('AuthorDiversityFloor').raw}). Space posts so fewer of yours "
                    "compete in one For You ranking. The floor is the multiplier the extra posts "
                    "approach, not a deletion."
                ),
                catalog.vm("AuthorDiversityDecay"),
            )
        )

    if cold["status"] == "eligible_pending_runtime" and draft.post_type in ("original", "quote"):
        cap = catalog.hm("ColdStartFollowerCap")
        window = catalog.hm("ColdStartMaxPostAgeSecs")
        recs.append(
            _rec(
                "cold_start_window",
                "info",
                (
                    f"Cold-start window is open: original or quote, followers <= {cap.value}, "
                    f"age <= {window.value}s, home impressions under "
                    f"{catalog.hm('ColdStartImpressionThreshold').value}. "
                    "Home mixer can lift one such post per request onto rank index "
                    f"{catalog.hm('ColdStartSlotMin').value} "
                    f"(slot max {catalog.hm('ColdStartSlotMax').value}, exclusive) "
                    "after it is already inside the top "
                    f"{catalog.hm('LowImpressionsMaxPositionRatio').raw} of nonzero scores. "
                    "Early engagement in this window is what the lift can still see."
                ),
                cap,
            )
        )
    elif cold["status"] == "ineligible" and any("ColdStartMaxPostAgeSecs" in item for item in cold["ineligible"]):
        if age_verdict(draft.age_seconds, int(catalog.number(catalog.const(FILES["hm_config"], "MAX_POST_AGE")))) == "keep":
            recs.append(
                _rec(
                    "past_cold_start_still_in_window",
                    "info",
                    (
                        "The cold-start age window has closed. AgeFilter still keeps the post until "
                        f"{catalog.const(FILES['hm_config'], 'MAX_POST_AGE').value} seconds."
                    ),
                    catalog.hm("ColdStartMaxPostAgeSecs"),
                )
            )
    elif cold["status"] == "unknown":
        recs.append(
            _rec(
                "cold_start_unknown_followers",
                "info",
                "Pass author_followers to evaluate the cold-start follower cap "
                f"({catalog.hm('ColdStartFollowerCap').value}).",
                catalog.hm("ColdStartFollowerCap"),
            )
        )

    if reply["shape_eligible"] and reply["boost"] != 0 and draft.is_mutual_follow is True:
        recs.append(
            _rec(
                "mutual_reply_boost",
                "info",
                (
                    f"A viewer who mutually follows you weights P(reply) at {_fmt_mult(reply['mutual_weight'])} "
                    f"on this {draft.post_type} (ReplyWeight {_fmt_mult(reply['base'])} + "
                    f"BidirectionalFollowReplyWeightBoost {_fmt_mult(reply['boost'])}). "
                    "A reply you write does not receive that boost. The higher weight sits on the "
                    "original or quote you want a mutual to answer."
                ),
                catalog.vm("BidirectionalFollowReplyWeightBoost"),
            )
        )
    elif draft.post_type == "reply" and draft.is_mutual_follow is True:
        recs.append(
            _rec(
                "mutual_boost_not_on_replies",
                "medium",
                (
                    "is_mutual_follow does not raise the reply-term weight of a reply. "
                    "bidirectional_boost_eligible requires an original or quote. "
                    f"This reply keeps ReplyWeight {_fmt_mult(reply['base'])}. "
                    "Use the reply to build the mutual, and put the stronger ask in an original or quote, "
                    f"where a mutual viewer's P(reply) is weighted {_fmt_mult(reply['base'] + reply['boost'])}."
                ),
                catalog.formula("bidirectional_boost_eligible"),
            )
        )

    if video.get("present"):
        recs.extend(_video_recs(draft, catalog, video))
    elif draft.has_image:
        recs.append(
            _rec(
                "photo_expand",
                "info",
                (
                    f"PhotoExpandWeight is {catalog.vm('PhotoExpandWeight').raw}. "
                    "Content dedup drops a later post that repeats this media id or md5 when "
                    f"ContentDedupEnabled is {str(catalog.vm('ContentDedupEnabled').value).lower()}."
                ),
                catalog.vm("PhotoExpandWeight"),
            )
        )

    if draft.has_external_link:
        visible = text_without_urls(draft.text)
        demotion = catalog.vm("NegativityDemotionEnabled")
        detail = (
            f"OpenLinkWeight is {catalog.vm('OpenLinkWeight').raw}. "
            f"NegativityDemotionEnabled is {str(demotion.value).lower()} "
            f"(open-link ratio {catalog.vm('NegativityDemotionOpenLinkRatio').raw}, "
            f"multiplier {catalog.vm('NegativityDemotionMultiplier').raw}). "
        )
        if demotion.value:
            detail += (
                "The demotion compares predicted open-link probability with the rest of the request, "
                "which a draft does not include. "
            )
        else:
            detail += "That demotion is off at the current default. "
        detail += (
            "Dwell, click-dwell, and not-dwelled still apply to the on-platform post. "
            f"Text outside the URL is {len(visible)} characters."
        )
        recs.append(_rec("external_link", "info", detail, catalog.vm("OpenLinkWeight")))

    for flag in text_flags:
        if flag["id"] == "short_text":
            recs.append(
                _rec(
                    "short_text",
                    "info",
                    (
                        f"{flag['summary']} DwellWeight is {catalog.vm('DwellWeight').raw}, "
                        f"ContClickDwellTimeWeight is {catalog.vm('ContClickDwellTimeWeight').raw}, "
                        f"ContDwellTimeWeight is {catalog.vm('ContDwellTimeWeight').raw}, and "
                        f"NotDwelledWeight is {catalog.vm('NotDwelledWeight').raw}. "
                        "Those terms scale predicted read time, and the character threshold is a "
                        "checker heuristic. Give the reader a reason to finish the post."
                    ),
                    catalog.vm("ContClickDwellTimeWeight"),
                )
            )
        elif flag["id"] == "empty_text":
            recs.append(
                _rec(
                    "empty_text",
                    "medium",
                    "Add the post text. Dwell terms have nothing to score, and the checker cannot lint an empty draft.",
                    catalog.vm("DwellWeight"),
                )
            )
        elif flag["id"].startswith("bait:") or flag["id"] in ("all_caps", "exclamation"):
            recs.append(
                _rec(
                    flag["id"],
                    "medium" if flag["severity"] == "medium" else "info",
                    (
                        f"{flag['summary'][0].upper() + flag['summary'][1:]}. "
                        "This pattern is a checker heuristic, not a matcher shipped in the repo. "
                        "NotInterestedWeight, MuteAuthorWeight, BlockAuthorWeight, and ReportWeight "
                        "scale the predicted probability of those actions. "
                        "If labeling marks the account EngagementSpammer or the reply DownrankSpamReply, "
                        "non-followers lose the post."
                    ),
                    catalog.vm("NotInterestedWeight"),
                )
            )
    return recs


def _video_recs(draft, catalog, video) -> list[dict]:
    recs = []
    vqv = "passes" if video["vqv_length_eligible"] else "fails"
    completion = "passes" if video["completion_length_eligible"] else "fails"
    recs.append(
        _rec(
            "video_gates",
            "info",
            (
                f"Video is {video['duration_ms']} ms. The VQV length gate (duration > "
                f"{video['min_video_duration_ms']} ms) {vqv}. The completion length gate "
                f"(duration > {video['completion_min_video_duration_ms']} ms) {completion}. "
                f"VqvWeight is {_fmt_mult(video['vqv_weight'])} and CompletionWeight is "
                f"{_fmt_mult(video['completion_weight'])}, "
                "so neither gate changes the default weighted sum. "
                f"VideoContinuationWeight is {_fmt_mult(video['video_continuation_weight'])} on "
                "P(video open) times predicted continuation seconds. "
                f"NotDwelledWeight is {catalog.vm('NotDwelledWeight').raw}. "
                "Hold the opening so the viewer does not scroll past, and make the rest worth watching. "
                f"PostVideoWeight is {catalog.vm('PostVideoWeight').raw} on label "
                f"{catalog.posted_video_label.value}; the repo names that label and does not define the action. "
                "The home-mixer follower gate "
                f"(viewer followers >= {video['viewer_follower_gate']} disables VQV) "
                "is on the local value-model path, and VMRankerEnableFallback is "
                f"{str(catalog.hm('VMRankerEnableFallback').value).lower()}."
            ),
            catalog.vm("VideoContinuationWeight"),
        )
    )
    return recs


def diversity_on_discount(factor: float) -> bool:
    return factor < 1 - 1e-12


def _batch_notes(drafts: list[Draft], rows: list[dict], catalog: Catalog) -> dict:
    per_draft: list[list[dict]] = [[] for _ in drafts]
    dedup_enabled = catalog.flag(catalog.vm("ContentDedupEnabled"))
    use_md5 = catalog.flag(catalog.vm("ContentDedupUseMd5"))
    seen_media: dict[str, str] = {}
    seen_md5: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    dedup_hits = []
    text_hits = []
    for draft, bucket in zip(drafts, per_draft):
        if dedup_enabled and draft.media_id:
            previous = seen_media.get(draft.media_id)
            if previous:
                hit = {"id": draft.id, "media_id": draft.media_id, "earlier_id": previous}
                dedup_hits.append(hit)
                bucket.append(
                    _rec(
                        "content_dedup_media",
                        "high",
                        (
                            f"Content dedup already saw media id {draft.media_id} on {previous}. "
                            "The lower-scored of the two is dropped. Use a different media id and file."
                        ),
                        catalog.vm("ContentDedupEnabled"),
                    )
                )
            else:
                seen_media[draft.media_id] = draft.id
        if dedup_enabled and use_md5 and draft.media_md5:
            previous = seen_md5.get(draft.media_md5)
            if previous:
                dedup_hits.append({"id": draft.id, "media_md5": draft.media_md5, "earlier_id": previous})
                bucket.append(
                    _rec(
                        "content_dedup_md5",
                        "high",
                        (
                            f"Content dedup already saw media md5 {draft.media_md5} on {previous} "
                            "(ContentDedupUseMd5 is true). The lower-scored copy is dropped."
                        ),
                        catalog.vm("ContentDedupUseMd5"),
                    )
                )
            else:
                seen_md5[draft.media_md5] = draft.id
        normalized = " ".join(draft.text.split()).casefold()
        if normalized:
            previous = seen_text.get(normalized)
            if previous:
                text_hits.append({"id": draft.id, "earlier_id": previous})
                bucket.append(
                    _rec(
                        "duplicate_text",
                        "medium",
                        (
                            f"This text repeats {previous}. Content dedup keys on post id, quoted or source "
                            "post id, media id, and media md5, not on the raw string. "
                            "DUPLICATE_CONTENT is a visibility label that drops the post for non-authors "
                            "when that label is applied. Rewrite the second copy."
                        ),
                        catalog.rules["DUPLICATE_CONTENT_DROP_UNSPECIFIED"],
                    )
                )
            else:
                seen_text[normalized] = draft.id

    conversations: dict[str, list[str]] = {}
    for draft in drafts:
        if draft.conversation_id:
            conversations.setdefault(draft.conversation_id, []).append(draft.id)
    conversation_hits = []
    for conv_id, ids in conversations.items():
        if len(ids) < 2:
            continue
        conversation_hits.append({"conversation_id": conv_id, "ids": ids})
        for draft, bucket in zip(drafts, per_draft):
            if draft.id in ids:
                bucket.append(
                    _rec(
                        "conversation_dedup",
                        "medium",
                        (
                            f"DedupConversationFilter keeps the highest-scored post in conversation "
                            f"{conv_id} ({', '.join(ids)}). Make the root the one you want seen. "
                            "The checker has no Phoenix scores, so it does not pick a winner."
                        ),
                        catalog.formula("conversation_dedup"),
                    )
                )
    return {
        "count": len(drafts),
        "content_dedup": dedup_hits,
        "duplicate_text": text_hits,
        "conversations": conversation_hits,
        "per_draft": per_draft,
    }


def _assign_diversity_exponents(drafts: list[Draft]) -> None:
    seen: dict[str, int] = {}
    for draft in drafts:
        if draft.recent_post_count_in_window is not None:
            draft.k = draft.recent_post_count_in_window
        else:
            draft.k = seen.get(draft.author_id, 0)
        seen[draft.author_id] = seen.get(draft.author_id, 0) + 1


def _negative(catalog: Catalog) -> dict:
    names = (
        "ReportWeight",
        "NotInterestedWeight",
        "MuteAuthorWeight",
        "BlockAuthorWeight",
        "NotDwelledWeight",
    )
    return {
        "weights": [catalog.vm(name).as_public() for name in names],
        "negativity_demotion_enabled": catalog.vm("NegativityDemotionEnabled").as_public(),
        "negativity_demotion_multiplier": catalog.vm("NegativityDemotionMultiplier").as_public(),
        "note": catalog.interpretation.value,
    }


def _signal_priority(catalog: Catalog) -> list[dict]:
    rows = []
    for name in (
        "PostVideoWeight",
        "ShareViaCopyLinkWeight",
        "QuoteWeight",
        "ReplyWeight",
        "ShareViaDmWeight",
        "FollowAuthorWeight",
        "ShareWeight",
        "RetweetWeight",
        "FavoriteWeight",
        "ContClickDwellTimeWeight",
        "ClickWeight",
        "OpenLinkWeight",
        "DwellWeight",
        "PhotoExpandWeight",
        "QuotedClickWeight",
        "PostUnexploredWeight",
        "ProfileVisitSecsWeight",
        "ContDwellTimeWeight",
        "VideoContinuationWeight",
    ):
        sourced = catalog.vm(name)
        value = float(catalog.number(sourced))
        if value == 0:
            continue
        item = {"name": name, "value": value, "source": _src(sourced)}
        if name == "PostVideoWeight":
            item["label"] = catalog.posted_video_label.value
            item["caveat"] = "The repo maps IsPostedVideo to this label and does not define the action."
        if name == "RetweetWeight":
            item["caveat"] = "This multiplies P(the viewer reposts). It is not a bonus for publishing a repost."
        rows.append(item)
    rows.sort(key=lambda item: item["value"], reverse=True)
    return rows


def _visibility_watch(draft: Draft, catalog: Catalog) -> list[dict]:
    watched = []
    for name in VISIBILITY_RULES:
        rule = catalog.rules[name]
        labels = set(rule.labels)
        # Tweet-level reply labels apply to replies. Account labels with the same
        # name still suppress every post from that account for non-followers.
        if (
            draft.post_type != "reply"
            and "USER_LABEL" not in name
            and labels
            and labels <= REPLY_LABELS
        ):
            continue
        watched.append(rule.as_public())
    return watched


def _notes(catalog: Catalog) -> list[dict]:
    return [
        {
            "id": "self_tweet",
            "text": (
                "SelfTweetFilter removes a post when the viewer is the author. "
                "Your own For You will not show this draft. The verdicts above are for other viewers."
            ),
            "source": _src_formula(catalog, "self_tweet"),
        },
        {
            "id": "served_ids",
            "text": (
                "PreviouslyServedPostsFilter excludes a post id for "
                f"{catalog.hm('ExcludeServedTweetIdsDuration').value} minutes "
                f"(up to {catalog.hm('ExcludeServedTweetIdsNumber').value} ids). "
                "A new draft has a new id, so that window does not limit cadence."
            ),
            "source": _src(catalog.hm("ExcludeServedTweetIdsDuration")),
        },
    ]


def _scoring_path(catalog: Catalog) -> dict:
    fallback = catalog.hm("VMRankerEnableFallback")
    return {
        "name": "vm-ranker",
        "fallback_enabled": fallback.value,
        "source": _src(fallback),
        "local_fallback": {
            "enable_author_diversity": catalog.fallback["enable_author_diversity"].as_public(),
            "oon_rescore_in_network_replies_retweets": catalog.fallback[
                "oon_rescore_in_network_replies_retweets"
            ].as_public(),
            "video_continuation": catalog.fallback["video_continuation"].as_public(),
        },
    }


def _viewer_assumption(catalog: Catalog) -> dict:
    threshold = catalog.vm("NewUserAgeThresholdSecs")
    factors = [
        float(catalog.number(catalog.vm(name)))
        for name in (
            "OonEngagementWeightFactor",
            "OonDwellTimeWeightFactor",
            "InNetworkEngagementWeightFactor",
            "InNetworkDwellTimeWeightFactor",
        )
    ]
    return {
        "new_user_age_threshold_secs": threshold.as_public(),
        "new_user_branch_reachable": int(catalog.number(threshold)) > 0,
        "class_factors_configured": class_factors_configured(*factors),
        "oon_weight_factor": catalog.vm("OonWeightFactor").as_public(),
        "topic_oon_weight_factor": catalog.vm("TopicOonWeightFactor").as_public(),
        "note": (
            "Verdicts assume an established For You viewer, not a topic request. "
            "NewUserAgeThresholdSecs is 0, so the new-user OON branch does not fire. "
            "The class-factor values are negative, which class_factors treats as unset, "
            "so the single OonWeightFactor is the out-of-network multiplier."
            if int(catalog.number(threshold)) == 0 and not class_factors_configured(*factors)
            else "Re-read the OON factor block. A class factor or new-user threshold is configured."
        ),
    }


def _unevaluable(catalog: Catalog) -> list[dict]:
    retrieval = catalog.retrieval_note
    items = [
        {
            "name": "Phoenix probabilities",
            "reason": catalog.interpretation.value,
        },
        {
            "name": "ViewerMutedKeywordFilter",
            "reason": "Token match against the viewer's muted keywords. This draft does not include that list.",
        },
        {
            "name": "DPP rerank",
            "reason": (
                f"DppEnabled is {str(catalog.vm('DppEnabled').value).lower()}, theta {catalog.vm('DppTheta').raw}, "
                f"max selected rank {catalog.vm('DppMaxSelectedRank').value}. "
                "It reorders by embedding. This checker does not see embeddings."
            ),
        },
    ]
    if retrieval is not None:
        items.append(
            {
                "name": "Phoenix retrieval read-through",
                "reason": retrieval.value,
                "source": _src(retrieval),
            }
        )
    return items


def _verdict_line(audiences: dict) -> str:
    parts = []
    for name, label in (("followers", "followers"), ("non_followers", "non-followers")):
        audience = audiences[name]
        if audience["distribution"] == "dropped":
            reason = next(item["name"] for item in audience["filters"] if item["verdict"] == "drop")
            parts.append(f"dropped for {label} ({reason})")
        elif audience["distribution"] == "unknown":
            parts.append(f"unknown for {label}")
        else:
            parts.append(
                f"{audience['distribution']} for {label} at x{_fmt_mult(audience['combined_multiplier'])}"
            )
    return "; ".join(parts)


def _rec(ident: str, severity: str, text: str, source) -> dict:
    if hasattr(source, "path"):
        src = _src(source)
    else:
        src = {"path": source.path, "line": source.line, "name": source.name}
    return {"id": ident, "severity": severity, "text": text, "source": src}


def _src(sourced) -> dict:
    name = getattr(sourced, "name", None)
    if not name:
        name = getattr(sourced, "const", None)
    return {"path": sourced.path, "line": sourced.line, "name": name}


def _src_formula(catalog: Catalog, name: str) -> dict:
    formula = catalog.formula(name)
    return {"path": formula.path, "line": formula.line, "name": formula.name}


def _video(raw: dict, index: int) -> tuple[int | None, bool]:
    if raw.get("video_duration_ms") is not None:
        ms = _require_int(raw["video_duration_ms"], index, "video_duration_ms")
        if ms < 0:
            raise CheckError(f"draft {index} video_duration_ms cannot be negative")
        return ms, True
    if raw.get("video_seconds") is not None:
        try:
            seconds = float(raw["video_seconds"])
        except (TypeError, ValueError) as exc:
            raise CheckError(f"draft {index} video_seconds must be a number") from exc
        if seconds < 0:
            raise CheckError(f"draft {index} video_seconds cannot be negative")
        return int(round(seconds * 1000)), True
    has_video = False
    if "has_video" in raw and raw["has_video"] is not None:
        has_video = _optional_bool(raw, "has_video", index, default=False)
    return None, has_video


def _hours_to_seconds(value, index: int) -> int:
    try:
        hours = float(value)
    except (TypeError, ValueError) as exc:
        raise CheckError(f"draft {index} hours_since_post must be a number") from exc
    if hours < 0:
        raise CheckError(f"draft {index} hours_since_post cannot be negative")
    # Integer hours stay exact. Fractional hours round to the nearest second.
    return int(round(hours * 3600))


def _optional_int(raw: dict, name: str, index: int) -> int | None:
    if name not in raw or raw[name] is None:
        return None
    return _require_int(raw[name], index, name)


def _require_int(value, index: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckError(f"draft {index} field {name} must be a number")
    if isinstance(value, float) and not value.is_integer():
        raise CheckError(f"draft {index} field {name} must be a whole number")
    return int(value)


def _optional_bool(raw: dict, name: str, index: int, default: bool) -> bool:
    if name not in raw or raw[name] is None:
        return default
    value = raw[name]
    if not isinstance(value, bool):
        raise CheckError(f"draft {index} field {name} must be true or false")
    return value


def _optional_bool_or_none(raw: dict, name: str, index: int) -> bool | None:
    if name not in raw or raw[name] is None:
        return None
    value = raw[name]
    if not isinstance(value, bool):
        raise CheckError(f"draft {index} field {name} must be true or false")
    return value


def _optional_str(value) -> str | None:
    if value is None:
        return None
    return str(value)


def _fmt_mult(value: float) -> str:
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def drafts_have_drops(result: dict) -> bool:
    for draft in result["drafts"]:
        for audience in draft["audiences"].values():
            if audience["distribution"] == "dropped":
                return True
    return False
