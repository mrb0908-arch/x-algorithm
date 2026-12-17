# post-checker

A pre-post linter for For You drafts. It reads scoring weights, author-diversity
decay, out-of-network multipliers, age limits, cold-start gates, video gates,
and the spam-related visibility rules from this checkout and applies them to a
single draft or a JSON batch.

It does not compile the monorepo, call Phoenix, or invent a reach number.
Weights scale predicted probabilities. A draft does not include those
probabilities, so the report lists distribution verdicts, multipliers, and
edits instead of a fake score.

The tool lives entirely under `tools/post-checker/`. It only reads the rest of
the repository. Upstream syncs with `xai-org/x-algorithm` can replace those
sources; this directory stays out of the way. If a formula the checker depends
on changes, `load` fails instead of keeping the old assumption.

Python 3.10+ standard library only.

## Quickstart

From the repository root:

```bash
python3 tools/post-checker/post_checker.py --show-params
python3 tools/post-checker/post_checker.py params --json

python3 tools/post-checker/post_checker.py \
  --text "Lead with the post you want strangers to finish." \
  --post-type original \
  --author-followers 12000 \
  --is-mutual-follow

python3 tools/post-checker/post_checker.py \
  --batch tools/post-checker/examples/batch.json \
  --json
```

Stdin works for one draft or for JSON:

```bash
echo "A quote that can stand on its own." | python3 tools/post-checker/post_checker.py --post-type quote --author-followers 12000

python3 tools/post-checker/post_checker.py --fail-on-drop --json <<'JSON'
{"text": "Detail for people already in the thread.", "post_type": "reply", "author_followers": 12000}
JSON
```

`--fail-on-drop` exits 1 when any audience is removed by an extracted filter
(age, Thunder retention for followers, or `OONRetweetReplyFilter`). Exit 2
means the input or the source parse failed.

## What a report answers

For each draft, and for followers and non-followers separately:

- `AgeFilter` (`MAX_POST_AGE`) and Thunder's in-network retention.
- `OONRetweetReplyFilter`. With `EnablePhoenixOonReplies` false, a reply or
  repost is removed for viewers who do not follow you. A reply with a missing
  parent is removed for followers too.
- The out-of-network multiplier (`OonWeightFactor`) and the in-network rescore
  that also applies it to replies and reposts from accounts the viewer follows.
- Author diversity `(1 - floor) * decay^k + floor`. `k` is
  `recent_post_count_in_window` when that field is set, otherwise the number of
  earlier same-author drafts in the batch. An explicit `k` does not rewrite the
  neighbors.
- Cold-start eligibility: original or quote, follower cap, age, home
  impressions. Rank position, viewer language, and the one-post-per-request
  lift stay runtime checks, because a draft has no Phoenix scores.
- Video length gates (`duration > MinVideoDurationMs`, `duration > CompletionMinVideoDurationMs`)
  next to the weights on VQV, completion, and video continuation.
- Negative-action weights (report, not interested, mute, block, not dwelled)
  and whether negativity demotion is enabled.
- Visibility rules that drop labeled spam, low-quality, or duplicate posts.
  The checker does not know whether a label is already on the account.
- Checker-only text heuristics (engagement bait, all caps, very short
  originals). Those are marked `checker_heuristic`. They are not matchers from
  this repo. `--no-heuristics` turns them off.

`SelfTweetFilter` drops the post when the viewer is the author, so the verdicts
are for other people.

## Batch fields

A batch is a list, or `{"drafts": [...]}`.

| Field | Meaning |
| --- | --- |
| `text` | Draft copy. A URL in the text sets `has_external_link` when that flag is omitted. |
| `post_type` | `original`, `reply`, `quote`, or `repost` (`retweet` is accepted as `repost`). Omitted means `original`. |
| `author_followers` | Compared with `ColdStartFollowerCap`. Omitted leaves cold start unknown. |
| `hours_since_post` / `age_seconds` | Age. Omitted means 0 (not posted yet). `age_seconds` wins if both are set. |
| `home_impressions` | Compared with `ColdStartImpressionThreshold` using `<`. Omitted means 0. |
| `is_mutual_follow` | Whether to apply the mutual reply-weight boost. The boost requires an original or quote. |
| `recent_post_count_in_window` | Author-diversity exponent `k` (other posts from you treated as ranking above this one). |
| `video_seconds` / `video_duration_ms` | Strict `>` gates. `video_duration_ms` wins if both are set. |
| `has_image`, `has_external_link` | Booleans. |
| `media_id`, `media_md5` | Content-dedup keys. A repeat in the batch flags the later item. |
| `conversation_id` | `DedupConversationFilter` keeps one post per conversation. |
| `parent_missing` | Reply whose parent is gone. |
| `author_id` | Diversity grouping. Default `self`. |
| `replies_to_root`, `is_phoenix_retrieval` | Used only if `EnablePhoenixOonReplies` is true. |

CLI flags map onto the same fields for a single `--text` draft. On a JSON
batch, a flag fills a field the object left out.

## Tests

```bash
cd tools/post-checker
python3 -m unittest discover -s tests -v
```

The live-repo tests open `vm-ranker/params.rs`, `home-mixer/params/param.rs`,
and the filter sources. When those defaults move, update the snapshot asserts
in `tests/test_extract.py` after confirming the new values are what the parser
read.
