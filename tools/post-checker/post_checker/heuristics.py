"""Draft-text flags that are not encoded in the algorithm repo.

Visibility filtering drops posts after a label is applied. This repo does not
ship the text matchers that produce those labels. The patterns here are a
separate, conservative lint so a draft can be revised before it invites a
not-interested, mute, block, or report.
"""

from __future__ import annotations

import re

# Checker threshold, not a value from the ranking source.
SHORT_TEXT_CHARS = 40

_BAIT = (
    ("like_and_retweet", re.compile(r"\blike and (?:rt|retweet)\b", re.I), "like-and-retweet bait"),
    ("retweet_if", re.compile(r"\b(?:retweet|rt) if\b", re.I), "conditional retweet bait"),
    ("follow_bait", re.compile(r"\bfollow (?:me|for follow|back)\b|\bf4f\b", re.I), "follow bait"),
    (
        "tag_a_friend",
        re.compile(r"\btag (?:a |your )?(?:friend|someone)\b", re.I),
        "tag-a-friend bait",
    ),
    ("smash_like", re.compile(r"\bsmash (?:that |the )?like\b", re.I), "smash-like bait"),
    (
        "notifications",
        re.compile(r"\bturn on (?:post )?notifications\b", re.I),
        "notification bait",
    ),
    (
        "comment_bait",
        re.compile(r"\b(?:comment|reply)\s+(?:below|['\"]yes['\"]|yes\b)", re.I),
        "comment bait",
    ),
    ("drop_a_comment", re.compile(r"\bdrop a comment\b", re.I), "comment bait"),
    ("giveaway", re.compile(r"\bgiveaway\b", re.I), "giveaway language"),
    ("wont_believe", re.compile(r"\byou won'?t believe\b", re.I), "curiosity-gap bait"),
    ("ratio_this", re.compile(r"\bratio this\b", re.I), "ratio bait"),
)

_URL = re.compile(r"https?://\S+|www\.\S+|\bt\.co/\S+", re.I)


def find_url(text: str) -> bool:
    return _URL.search(text or "") is not None


def text_without_urls(text: str) -> str:
    return _URL.sub(" ", text or "").strip()


def lint_text(text: str, post_type: str, has_video: bool) -> list[dict]:
    findings = []
    body = text or ""
    stripped = body.strip()
    if not stripped:
        findings.append(
            {
                "id": "empty_text",
                "origin": "checker_heuristic",
                "severity": "medium",
                "summary": "The draft has no text.",
            }
        )
        return findings

    for ident, pattern, summary in _BAIT:
        if pattern.search(stripped):
            findings.append(
                {
                    "id": f"bait:{ident}",
                    "origin": "checker_heuristic",
                    "severity": "medium",
                    "summary": summary,
                }
            )

    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) >= 12 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.8:
        findings.append(
            {
                "id": "all_caps",
                "origin": "checker_heuristic",
                "severity": "low",
                "summary": "Most of the draft is uppercase.",
            }
        )

    if stripped.count("!") >= 4:
        findings.append(
            {
                "id": "exclamation",
                "origin": "checker_heuristic",
                "severity": "low",
                "summary": "The draft uses four or more exclamation marks.",
            }
        )

    visible = text_without_urls(stripped)
    if post_type in ("original", "quote") and not has_video and len(visible) < SHORT_TEXT_CHARS:
        findings.append(
            {
                "id": "short_text",
                "origin": "checker_heuristic",
                "severity": "info",
                "summary": (
                    f"The original text is {len(visible)} characters, under the checker "
                    f"threshold of {SHORT_TEXT_CHARS}."
                ),
                "threshold_chars": SHORT_TEXT_CHARS,
                "chars": len(visible),
            }
        )
    return findings
