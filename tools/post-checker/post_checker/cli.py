"""Command line for the pre-post checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from post_checker import __version__
from post_checker.check import CheckError, check_batch, drafts_have_drops, parse_draft, parse_drafts
from post_checker.extract import ExtractError, find_repo_root, load_catalog
from post_checker.report import render_check, render_params


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    wants_params = args.show_params or args.command == "params"
    if (
        not wants_params
        and args.text is None
        and args.batch is None
        and sys.stdin.isatty()
    ):
        parser.print_help(sys.stderr)
        return 2
    try:
        root = Path(args.repo_root).resolve() if args.repo_root else find_repo_root()
        catalog = load_catalog(root)
    except ExtractError as exc:
        print(f"post-checker: {exc}", file=sys.stderr)
        return 2

    if wants_params:
        payload = catalog.as_public()
        if args.json:
            _dump(payload)
        else:
            sys.stdout.write(render_params(catalog))
        return 0

    try:
        drafts = _drafts_from_args(args)
        result = check_batch(
            drafts,
            catalog,
            heuristics=not args.no_heuristics,
            viewer_followers=args.viewer_followers,
        )
    except CheckError as exc:
        print(f"post-checker: {exc}", file=sys.stderr)
        return 2

    if args.json:
        _dump(result)
    else:
        sys.stdout.write(render_check(result))
    if args.fail_on_drop and drafts_have_drops(result):
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="post-checker",
        description=(
            "Lint a draft or a batch against the For You defaults in this checkout. "
            "Weights and filters are parsed from the Rust sources."
        ),
    )
    parser.add_argument("command", nargs="?", choices=("params", "check"))
    parser.add_argument("--show-params", action="store_true", help="print extracted parameters and source paths")
    parser.add_argument("--json", action="store_true", help="write JSON instead of the text report")
    parser.add_argument("--repo-root", help="checkout root (default: walk up from this file)")
    parser.add_argument("--text", help="draft text; use - to read stdin")
    parser.add_argument("--post-type", choices=("original", "reply", "quote", "repost", "retweet", "post"))
    parser.add_argument("--video-seconds", type=float)
    parser.add_argument("--video-duration-ms", type=int)
    parser.add_argument("--has-image", action="store_true")
    parser.add_argument("--has-external-link", action="store_true")
    parser.add_argument("--is-mutual-follow", action="store_true")
    parser.add_argument("--recent-post-count-in-window", type=int)
    parser.add_argument("--author-followers", type=int)
    parser.add_argument("--hours-since-post", type=float)
    parser.add_argument("--age-seconds", type=int)
    parser.add_argument("--home-impressions", type=int)
    parser.add_argument("--author-id", default=None)
    parser.add_argument("--conversation-id")
    parser.add_argument("--media-id")
    parser.add_argument("--media-md5")
    parser.add_argument("--id")
    parser.add_argument("--parent-missing", action="store_true")
    parser.add_argument("--viewer-followers", type=int)
    parser.add_argument("--batch", help="JSON file of drafts, or - for stdin")
    parser.add_argument("--no-heuristics", action="store_true", help="skip checker-only text patterns")
    parser.add_argument(
        "--fail-on-drop",
        action="store_true",
        help="exit 1 when any audience is dropped by an extracted filter",
    )
    parser.add_argument("--version", action="version", version=f"post-checker {__version__}")
    return parser


def _drafts_from_args(args) -> list:
    if args.batch and args.text:
        raise CheckError("pass either --batch or --text, not both")
    if args.batch:
        raw = _read_batch(args.batch)
        return parse_drafts(raw)
    flags = _flag_draft(args)
    if args.text is not None:
        text = sys.stdin.read() if args.text == "-" else args.text
        flags["text"] = text
        return [parse_draft(flags, 1)]
    if args.command == "check" or not sys.stdin.isatty():
        raw = sys.stdin.read()
        if not raw.strip():
            raise CheckError("provide --text, --batch, or a draft on stdin")
        stripped = raw.lstrip()
        if stripped[0] in "[{":
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise CheckError(f"stdin is not valid JSON: {exc}") from exc
            return parse_drafts(_apply_flags(payload, flags))
        flags["text"] = raw
        return [parse_draft(flags, 1)]
    raise CheckError("provide --text, --batch, or stdin. Use --show-params to print extracted defaults.")


def _flag_draft(args) -> dict:
    raw = {}
    if args.post_type:
        raw["post_type"] = "repost" if args.post_type == "retweet" else args.post_type
        if args.post_type == "post":
            raw["post_type"] = "original"
    if args.video_seconds is not None:
        raw["video_seconds"] = args.video_seconds
    if args.video_duration_ms is not None:
        raw["video_duration_ms"] = args.video_duration_ms
    if args.has_image:
        raw["has_image"] = True
    if args.has_external_link:
        raw["has_external_link"] = True
    if args.is_mutual_follow:
        raw["is_mutual_follow"] = True
    if args.recent_post_count_in_window is not None:
        raw["recent_post_count_in_window"] = args.recent_post_count_in_window
    if args.author_followers is not None:
        raw["author_followers"] = args.author_followers
    if args.hours_since_post is not None:
        raw["hours_since_post"] = args.hours_since_post
    if args.age_seconds is not None:
        raw["age_seconds"] = args.age_seconds
    if args.home_impressions is not None:
        raw["home_impressions"] = args.home_impressions
    if args.author_id is not None:
        raw["author_id"] = args.author_id
    if args.conversation_id:
        raw["conversation_id"] = args.conversation_id
    if args.media_id:
        raw["media_id"] = args.media_id
    if args.media_md5:
        raw["media_md5"] = args.media_md5
    if args.id:
        raw["id"] = args.id
    if args.parent_missing:
        raw["parent_missing"] = True
    return raw


def _read_batch(spec: str):
    if spec == "-":
        raw = sys.stdin.read()
    else:
        path = Path(spec)
        if not path.is_file():
            raise CheckError(f"batch file not found: {spec}")
        raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CheckError(f"batch JSON is invalid: {exc}") from exc


def _as_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("drafts"), list):
        return payload["drafts"]
    return [payload]


def _apply_flags(payload, flags):
    """CLI flags fill fields the JSON left out. JSON values win."""
    if not flags:
        return payload
    items = _as_list(payload)
    merged = [_overlay(item, flags) for item in items]
    if isinstance(payload, dict) and "drafts" in payload:
        updated = dict(payload)
        updated["drafts"] = merged
        return updated
    if isinstance(payload, list):
        return merged
    return merged[0]


def _overlay(item, flags):
    if not isinstance(item, dict):
        return item
    merged = dict(item)
    for key, value in flags.items():
        merged.setdefault(key, value)
    return merged


def _dump(payload) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
