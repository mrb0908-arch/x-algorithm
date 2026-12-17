"""Read For You defaults from the checkout.

Numeric defaults come from `param!` macros and `const` items. Control-flow
the checker relies on is verified against the function bodies. If a future
upstream sync changes one of those bodies, loading fails instead of silently
keeping an old assumption.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


class ExtractError(Exception):
    """A required source value or formula could not be read."""


# Paths are locations to read, not copies of the values in those files.
FILES = {
    "vm_params": "vm-ranker/params.rs",
    "hm_params": "home-mixer/params/param.rs",
    "hm_config": "home-mixer/params/config.rs",
    "scoring": "xai-value-model/scoring.rs",
    "weights": "xai-value-model/weights.rs",
    "inputs": "xai-value-model/inputs.rs",
    "proto": "xai-value-model/proto.rs",
    "vm_value": "vm-ranker/scoring/value_model.rs",
    "hm_value": "home-mixer/scorers/value_model.rs",
    "oon_filter": "home-mixer/filters/oon_retweet_reply_filter.rs",
    "age_filter": "home-mixer/filters/age_filter.rs",
    "cold_start": "home-mixer/scorers/author_cold_start.rs",
    "candidates_util": "home-mixer/util/candidates_util.rs",
    "dedup": "vm-ranker/scoring/content_dedup.rs",
    "conversation": "home-mixer/filters/dedup_conversation_filter.rs",
    "self_tweet": "home-mixer/filters/self_tweet_filter.rs",
    "pipeline": "home-mixer/candidate_pipeline/phoenix_candidate_pipeline.rs",
    "thunder": "thunder/args.rs",
    "tweet_rules": "visibility-filtering/rules/tweet_rules.rs",
    "author_rules": "visibility-filtering/rules/author_rules.rs",
    "constants": "phoenix/xrex/data/recsys/constants.py",
    "readme": "README.md",
}

WEIGHT_PARAMS = (
    "FavoriteWeight",
    "ReplyWeight",
    "RetweetWeight",
    "PhotoExpandWeight",
    "VideoOpenWeight",
    "ClickWeight",
    "OpenLinkWeight",
    "ProfileClickWeight",
    "VqvWeight",
    "ShareWeight",
    "ShareViaDmWeight",
    "ShareViaCopyLinkWeight",
    "DwellWeight",
    "QuoteWeight",
    "QuotedClickWeight",
    "QuotedVqvWeight",
    "ContDwellTimeWeight",
    "ContClickDwellTimeWeight",
    "VideoContinuationWeight",
    "UserVideoContinuationWeight",
    "ProfileVisitSecsWeight",
    "FutureTime5mWeight",
    "FollowAuthorWeight",
    "PostUnexploredWeight",
    "PostUnexploredIncludeOutOfNetwork",
    "PostVideoWeight",
    "GrokAnalyzeWeight",
    "CompletionWeight",
    "NotInterestedWeight",
    "BlockAuthorWeight",
    "MuteAuthorWeight",
    "ReportWeight",
    "NotDwelledWeight",
    "BidirectionalFollowReplyWeightBoost",
    "BidirectionalFollowDwellWeightBoost",
)

FALLBACK_FIELDS = (
    "post_unexplored_include_out_of_network",
    "video_continuation",
    "user_video_continuation",
    "profile_visit_secs",
    "future_time_5m",
    "enable_author_diversity",
    "author_diversity_decay",
    "author_diversity_floor",
    "oon_rescore_in_network_replies_retweets",
)

VISIBILITY_RULES = (
    "DO_NOT_AMPLIFY_DROP_UNDESIRABLE",
    "SPAM_HIGH_RECALL_DROP_UNDESIRABLE",
    "SPAM_HIGH_RECALL_OON_DROP_UNDESIRABLE",
    "LOW_QUALITY_DROP_UNSPECIFIED",
    "DUPLICATE_CONTENT_DROP_UNSPECIFIED",
    "DUPLICATE_MENTION_UQF_DROP_UNSPECIFIED",
    "DOWNRANK_SPAM_REPLY_UQF_DROP_UNSPECIFIED",
    "RISKY_HIGH_VIZ_REPLY_OON_DROP_UNSPECIFIED",
    "NOT_GRADUATED_USER_LABEL_DROP_UNSPECIFIED",
    "AGATHA_SPAM_TOP_USER_USER_LABEL_DROP_UNSPECIFIED",
    "ENGAGEMENT_SPAMMER_USER_LABEL_DROP_UNSPECIFIED",
    "DOWNRANK_SPAM_REPLY_USER_LABEL_DROP_UNSPECIFIED",
    "DO_NOT_AMPLIFY_USER_LABEL_DROP_UNSPECIFIED",
)

REPLY_LABELS = {"DOWNRANK_SPAM_REPLY", "RISKY_HIGH_VIZ_REPLY"}


@dataclass
class Sourced:
    name: str
    value: object
    raw: str
    type_name: str
    path: str
    line: int
    key: str | None = None
    note: str | None = None

    def as_public(self) -> dict:
        item = {
            "name": self.name,
            "value": self.value,
            "raw": self.raw,
            "type": self.type_name,
            "path": self.path,
            "line": self.line,
        }
        if self.key is not None:
            item["key"] = self.key
        if self.note:
            item["note"] = self.note
        return item


@dataclass
class Formula:
    name: str
    path: str
    line: int
    excerpt: str

    def as_public(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "line": self.line,
            "excerpt": self.excerpt,
        }


@dataclass
class VisibilityRule:
    const: str
    rule_id: str
    audience: str
    action: str
    labels: list[str]
    when: str
    path: str
    line: int

    def as_public(self) -> dict:
        return {
            "const": self.const,
            "rule_id": self.rule_id,
            "audience": self.audience,
            "action": self.action,
            "labels": list(self.labels),
            "when": self.when,
            "path": self.path,
            "line": self.line,
        }


@dataclass
class Catalog:
    repo_root: Path
    params: dict[tuple[str, str], Sourced]
    consts: dict[tuple[str, str], Sourced]
    fallback: dict[str, Sourced]
    formulas: dict[str, Formula]
    rules: dict[str, VisibilityRule]
    sync: dict[str, Sourced]
    interpretation: Sourced
    posted_video_label: Sourced
    retrieval_note: Sourced | None
    clap: dict[tuple[str, str], Sourced] = field(default_factory=dict)

    def param(self, path: str, name: str) -> Sourced:
        try:
            return self.params[(path, name)]
        except KeyError as exc:
            raise ExtractError(f"missing param {name} in {path}") from exc

    def const(self, path: str, name: str) -> Sourced:
        try:
            return self.consts[(path, name)]
        except KeyError as exc:
            raise ExtractError(f"missing const {name} in {path}") from exc

    def vm(self, name: str) -> Sourced:
        return self.param(FILES["vm_params"], name)

    def hm(self, name: str) -> Sourced:
        return self.param(FILES["hm_params"], name)

    def formula(self, name: str) -> Formula:
        try:
            return self.formulas[name]
        except KeyError as exc:
            raise ExtractError(f"missing verified formula {name}") from exc

    def number(self, sourced: Sourced) -> int | float:
        if isinstance(sourced.value, bool) or not isinstance(sourced.value, (int, float)):
            raise ExtractError(
                f"{sourced.path}:{sourced.line} {sourced.name} is {sourced.raw!r}, not a number"
            )
        return sourced.value

    def flag(self, sourced: Sourced) -> bool:
        if not isinstance(sourced.value, bool):
            raise ExtractError(
                f"{sourced.path}:{sourced.line} {sourced.name} is {sourced.raw!r}, not a bool"
            )
        return sourced.value

    def weight_rows(self) -> list[dict]:
        rows = []
        vm_path = FILES["vm_params"]
        hm_path = FILES["hm_params"]
        for name in WEIGHT_PARAMS:
            primary = self.vm(name)
            row = primary.as_public()
            other = self.params.get((hm_path, name))
            if other is not None:
                row["home_mixer_param"] = {
                    "value": other.value,
                    "raw": other.raw,
                    "path": other.path,
                    "line": other.line,
                    "match": other.value == primary.value,
                }
            else:
                row["home_mixer_param"] = None
            fallback = _fallback_for_weight(name, self.fallback)
            if fallback is not None:
                row["home_mixer_fallback_literal"] = fallback.as_public()
            rows.append(row)
        rows.append(self.hm("VMRankerEnableFallback").as_public())
        return rows

    def group(self, names: list[tuple[str, str]]) -> list[dict]:
        items = []
        for kind, name in names:
            if kind == "vm":
                items.append(self.vm(name).as_public())
            elif kind == "hm":
                items.append(self.hm(name).as_public())
            elif kind == "const":
                path, const_name = name.split("::", 1)
                items.append(self.const(path, const_name).as_public())
            elif kind == "clap":
                path, field_name = name.split("::", 1)
                items.append(self.clap[(path, field_name)].as_public())
            elif kind == "fallback":
                items.append(self.fallback[name].as_public())
            else:
                raise ExtractError(f"unknown group kind {kind}")
        return items

    def as_public(self) -> dict:
        return {
            "tool": "post-checker",
            "repo_root": str(self.repo_root),
            "params_sync": {item.path: item.as_public() for item in self.sync.values()},
            "weights_interpretation": self.interpretation.as_public(),
            "posted_video_label": self.posted_video_label.as_public(),
            "retrieval_note": None
            if self.retrieval_note is None
            else self.retrieval_note.as_public(),
            "groups": {
                "weights": self.weight_rows(),
                "author_diversity": self.group(
                    [
                        ("vm", "EnableAuthorDiversity"),
                        ("vm", "AuthorDiversityDecay"),
                        ("vm", "AuthorDiversityFloor"),
                        ("fallback", "enable_author_diversity"),
                        ("fallback", "author_diversity_decay"),
                        ("fallback", "author_diversity_floor"),
                    ]
                ),
                "oon": self.group(
                    [
                        ("vm", "OonWeightFactor"),
                        ("vm", "EnableOonRescoreForInNetworkRepliesRetweets"),
                        ("vm", "TopicOonWeightFactor"),
                        ("vm", "NewUserOonWeightFactor"),
                        ("vm", "NewUserAgeThresholdSecs"),
                        ("vm", "OonEngagementWeightFactor"),
                        ("vm", "OonDwellTimeWeightFactor"),
                        ("vm", "InNetworkEngagementWeightFactor"),
                        ("vm", "InNetworkDwellTimeWeightFactor"),
                        ("hm", "EnablePhoenixOonReplies"),
                        ("hm", "PhoenixOonRepliesRootOnly"),
                        ("const", f"{FILES['vm_value']}::NEW_USER_MIN_FOLLOWING"),
                        ("const", f"{FILES['hm_config']}::NEW_USER_MIN_FOLLOWING"),
                        ("fallback", "oon_rescore_in_network_replies_retweets"),
                    ]
                ),
                "freshness": self.group(
                    [
                        ("const", f"{FILES['hm_config']}::MAX_POST_AGE"),
                        ("clap", f"{FILES['thunder']}::post_retention_seconds"),
                        ("hm", "ExcludeServedTweetIdsDuration"),
                        ("hm", "ExcludeServedTweetIdsNumber"),
                    ]
                ),
                "cold_start": self.group(
                    [
                        ("hm", "EnableViewerColdStart"),
                        ("hm", "ColdStartFollowerCap"),
                        ("hm", "ColdStartMaxPostAgeSecs"),
                        ("hm", "ColdStartImpressionThreshold"),
                        ("hm", "ColdStartSlotMin"),
                        ("hm", "ColdStartSlotMax"),
                        ("hm", "LowImpressionsMaxPositionRatio"),
                        ("hm", "EnableColdStartThompsonSampling"),
                        ("hm", "ColdStartBetaAlpha0"),
                        ("hm", "ColdStartBetaBeta0"),
                        ("hm", "ColdStartTsTopK"),
                        ("hm", "ColdStartImpressionScale"),
                        ("hm", "PhoenixMoeCodivertViewerIsControl"),
                        ("hm", "PhoenixMoeCodivertViewerIsTreatment"),
                    ]
                ),
                "video": self.group(
                    [
                        ("vm", "MinVideoDurationMs"),
                        ("vm", "CompletionMinVideoDurationMs"),
                        ("vm", "VqvWeight"),
                        ("vm", "CompletionWeight"),
                        ("vm", "VideoContinuationWeight"),
                        ("vm", "PostVideoWeight"),
                        ("hm", "MinVideoDurationMs"),
                        ("hm", "CompletionMinVideoDurationMs"),
                        ("const", f"{FILES['candidates_util']}::MAX_FOLLOWERS_THRESHOLD"),
                        ("fallback", "video_continuation"),
                    ]
                ),
                "negative_signals": self.group(
                    [
                        ("vm", "NotInterestedWeight"),
                        ("vm", "BlockAuthorWeight"),
                        ("vm", "MuteAuthorWeight"),
                        ("vm", "ReportWeight"),
                        ("vm", "NotDwelledWeight"),
                        ("vm", "NegativityDemotionEnabled"),
                        ("vm", "NegativityDemotionMultiplier"),
                        ("vm", "NegativityDemotionRepostLikeRatio"),
                        ("vm", "NegativityDemotionMinLikes"),
                        ("vm", "NegativityDemotionRequireBoth"),
                        ("vm", "NegativityDemotionOpenLinkRatio"),
                        ("vm", "NegativityDemotionReferenceSize"),
                    ]
                ),
                "content_dedup": self.group(
                    [
                        ("vm", "ContentDedupEnabled"),
                        ("vm", "ContentDedupUseMd5"),
                        ("vm", "DppEnabled"),
                        ("vm", "DppTheta"),
                        ("vm", "DppMaxSelectedRank"),
                    ]
                ),
                "visibility_rules": [self.rules[name].as_public() for name in VISIBILITY_RULES],
                "verified_formulas": [self.formulas[name].as_public() for name in self.formulas],
            },
        }


def find_repo_root(start: Path | None = None) -> Path:
    seeds = []
    if start is not None:
        seeds.append(Path(start).resolve())
    seeds.append(Path(__file__).resolve())
    seen = set()
    for seed in seeds:
        for candidate in (seed, *seed.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / FILES["vm_params"]).is_file():
                return candidate
    raise ExtractError(
        "could not find the x-algorithm checkout (looked for vm-ranker/params.rs)"
    )


def load_catalog(repo_root: Path | None = None) -> Catalog:
    root = Path(repo_root).resolve() if repo_root else find_repo_root()
    texts = {key: _read(root, rel) for key, rel in FILES.items()}

    params: dict[tuple[str, str], Sourced] = {}
    consts: dict[tuple[str, str], Sourced] = {}
    for key in ("vm_params", "hm_params", "hm_config", "candidates_util", "vm_value"):
        rel = FILES[key]
        found_params, found_consts = parse_rust_items(texts[key], rel)
        for item in found_params:
            slot = (rel, item.name)
            if slot in params:
                raise ExtractError(f"duplicate param {item.name} in {rel}")
            params[slot] = item
        for item in found_consts:
            consts[(rel, item.name)] = item

    clap = parse_clap_defaults(texts["thunder"], FILES["thunder"])
    fallback = parse_fallback_literals(texts["hm_value"], FILES["hm_value"])
    formulas = verify_formulas(texts)
    rules = parse_visibility_rules(texts)
    sync = {
        FILES["vm_params"]: _sync_stamp(texts["vm_params"], FILES["vm_params"]),
        FILES["hm_params"]: _sync_stamp(texts["hm_params"], FILES["hm_params"]),
    }
    interpretation = _interpretation(texts["hm_params"], FILES["hm_params"])
    posted = _posted_video_label(texts["constants"], FILES["constants"])
    retrieval = _retrieval_note(texts["readme"], FILES["readme"])

    catalog = Catalog(
        repo_root=root,
        params=params,
        consts=consts,
        fallback=fallback,
        formulas=formulas,
        rules=rules,
        sync=sync,
        interpretation=interpretation,
        posted_video_label=posted,
        retrieval_note=retrieval,
        clap=clap,
    )
    _require_catalog(catalog)
    return catalog


def parse_rust_items(text: str, path: str) -> tuple[list[Sourced], list[Sourced]]:
    """Parse `param!` macros and ALL_CAPS consts from one Rust file."""
    scanner = _Scanner(text, path)
    params: list[Sourced] = []
    consts: list[Sourced] = []
    while scanner.remaining():
        if scanner.peek() == '"':
            scanner.skip_string()
            continue
        if scanner.starts("//"):
            scanner.skip_line_comment()
            continue
        if scanner.starts("/*"):
            scanner.skip_block_comment()
            continue
        if scanner.starts("param!("):
            params.append(scanner.read_param(path))
            continue
        if scanner.at_const():
            consts.append(scanner.read_const(path))
            continue
        scanner.bump()
    return params, consts


def parse_param_macros(text: str, path: str = "<memory>") -> list[Sourced]:
    params, _consts = parse_rust_items(text, path)
    return params


def verify_function(text: str, fn_name: str, excerpt: str, path: str = "<memory>") -> Formula:
    line, body = _extract_fn(text, fn_name, path)
    compact_body = _compact(body)
    compact_excerpt = _compact(excerpt)
    if compact_excerpt not in compact_body:
        raise ExtractError(
            f"{path}:{line} fn {fn_name} no longer contains {excerpt!r}. "
            "The checker will not guess a replacement."
        )
    return Formula(fn_name, path, line, compact_excerpt)


class _Scanner:
    def __init__(self, text: str, path: str):
        self.text = text
        self.n = len(text)
        self.i = 0
        self.line = 1
        self.path = path

    def remaining(self) -> bool:
        return self.i < self.n

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        if j >= self.n:
            return ""
        return self.text[j]

    def starts(self, token: str) -> bool:
        return self.text.startswith(token, self.i)

    def bump(self) -> str:
        ch = self.text[self.i]
        self.i += 1
        if ch == "\n":
            self.line += 1
        return ch

    def skip_line_comment(self) -> None:
        while self.remaining() and self.peek() != "\n":
            self.bump()

    def skip_block_comment(self) -> None:
        self.bump()
        self.bump()
        while self.remaining() and not self.starts("*/"):
            self.bump()
        if self.starts("*/"):
            self.bump()
            self.bump()

    def skip_string(self) -> str:
        quote = self.bump()
        chars = [quote]
        while self.remaining():
            ch = self.bump()
            chars.append(ch)
            if ch == "\\":
                if self.remaining():
                    chars.append(self.bump())
                continue
            if ch == quote:
                return "".join(chars)
        raise ExtractError(f"{self.path}:{self.line} unterminated string")

    def at_const(self) -> bool:
        prefix = None
        if self.starts("pub const "):
            prefix = "pub const "
        elif self.starts("const ") and _boundary_before(self.text, self.i):
            prefix = "const "
        if prefix is None:
            return False
        j = self.i + len(prefix)
        match = re.match(r"[A-Z][A-Z0-9_]*", self.text[j:])
        if not match:
            return False
        rest = self.text[j + match.end() :]
        return rest.lstrip().startswith(":")

    def read_param(self, path: str) -> Sourced:
        line = self.line
        for _ in "param!(":
            self.bump()
        args = self._read_balanced(")")
        parts = [part.strip() for part in args if part.strip()]
        if len(parts) < 4:
            raise ExtractError(f"{path}:{line} param! has {len(parts)} arguments, expected 4")
        if len(parts) > 4:
            raise ExtractError(
                f"{path}:{line} param! has {len(parts)} top-level arguments; "
                "a default expression was split incorrectly"
            )
        name, type_name, key_tok, raw_default = parts
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ExtractError(f"{path}:{line} unusual param name {name!r}")
        key = _unquote(key_tok, path, line)
        value = _parse_literal(raw_default)
        return Sourced(name, value, raw_default.strip(), type_name.strip(), path, line, key)

    def read_const(self, path: str) -> Sourced:
        line = self.line
        if self.starts("pub const "):
            for _ in "pub const ":
                self.bump()
        else:
            for _ in "const ":
                self.bump()
        name = self._read_ident()
        self._skip_ws()
        if self.peek() != ":":
            raise ExtractError(f"{path}:{line} const {name} is missing a type")
        self.bump()
        type_name = self._read_until("=").strip()
        self.bump()  # =
        raw = self._read_until(";").strip()
        self.bump()  # ;
        value = _parse_literal(raw)
        if value == raw and _is_int_expr(raw):
            value = _eval_int_expr(raw, path, line)
        return Sourced(name, value, raw, type_name, path, line)

    def _read_ident(self) -> str:
        start = self.i
        if not (self.peek().isalpha() or self.peek() == "_"):
            raise ExtractError(f"{self.path}:{self.line} expected an identifier")
        while self.peek().isalnum() or self.peek() == "_":
            self.bump()
        return self.text[start : self.i]

    def _skip_ws(self) -> None:
        while self.peek() in " \t\r\n":
            self.bump()

    def _read_balanced(self, end: str) -> list[str]:
        return self._split_until(end, comma_split=True)

    def _read_until(self, end: str) -> str:
        parts = self._split_until(end, comma_split=False)
        return parts[0] if parts else ""

    def _split_until(self, end: str, comma_split: bool) -> list[str]:
        parts: list[str] = []
        buf: list[str] = []
        paren = brack = brace = 0
        while self.remaining():
            if self.peek() == '"':
                buf.append(self.skip_string())
                continue
            if self.starts("//"):
                self.skip_line_comment()
                continue
            if self.starts("/*"):
                self.skip_block_comment()
                continue
            ch = self.peek()
            if ch == "(":
                paren += 1
            elif ch == ")":
                if paren == 0 and brack == 0 and brace == 0 and end == ")":
                    parts.append("".join(buf))
                    self.bump()
                    return parts
                paren = max(0, paren - 1)
            elif ch == "[":
                brack += 1
            elif ch == "]":
                brack = max(0, brack - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == "," and comma_split and paren == brack == brace == 0:
                parts.append("".join(buf))
                buf = []
                self.bump()
                continue
            elif ch == end and paren == brack == brace == 0 and end != ")":
                parts.append("".join(buf))
                return parts
            buf.append(self.bump())
        raise ExtractError(f"{self.path}:{self.line} unclosed {end!r}")


def parse_clap_defaults(text: str, path: str) -> dict[tuple[str, str], Sourced]:
    found: dict[tuple[str, str], Sourced] = {}
    pattern = re.compile(r"#\[arg\(([^]]*)\)\]\s*pub\s+([A-Za-z0-9_]+)\s*:", re.S)
    for match in pattern.finditer(text):
        attr, field_name = match.group(1), match.group(2)
        number = re.search(r"default_value_t\s*=\s*(-?[0-9][0-9_]*)", attr)
        string = re.search(r'default_value\s*=\s*"([^"]*)"', attr)
        if number:
            raw = number.group(1)
            value = int(raw.replace("_", ""))
            type_name = "clap default_value_t"
        elif string:
            raw = string.group(1)
            value = raw
            type_name = "clap default_value"
        else:
            continue
        line = text.count("\n", 0, match.start()) + 1
        found[(path, field_name)] = Sourced(field_name, value, raw, type_name, path, line)
    if (path, "post_retention_seconds") not in found:
        raise ExtractError(f"{path} is missing clap default post_retention_seconds")
    return found


def parse_fallback_literals(text: str, path: str) -> dict[str, Sourced]:
    line, body, body_start = _extract_fn_span(text, "weights_for", path)
    marker = "ValueModelWeights"
    local = body.find(marker)
    if local < 0:
        raise ExtractError(f"{path}:{line} weights_for does not build ValueModelWeights")
    brace = body.find("{", local)
    if brace < 0:
        raise ExtractError(f"{path}:{line} ValueModelWeights is missing a body")
    struct_body, _end = _brace_body(body, brace)
    found: dict[str, Sourced] = {}
    field_re = re.compile(
        r"(?m)^[ \t]*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(true|false|-?[0-9][0-9_]*(?:\.[0-9]+)?)\s*,"
    )
    struct_start = body_start + brace + 1
    for match in field_re.finditer(struct_body):
        field_name, raw = match.group(1), match.group(2)
        if field_name not in FALLBACK_FIELDS:
            continue
        abs_off = struct_start + match.start()
        field_line = text.count("\n", 0, abs_off) + 1
        found[field_name] = Sourced(
            field_name,
            _parse_literal(raw),
            raw,
            "fallback literal",
            path,
            field_line,
            note="home-mixer local value model, used only when VMRanker falls back",
        )
    missing = [name for name in FALLBACK_FIELDS if name not in found]
    if missing:
        raise ExtractError(f"{path} weights_for is missing fallback literals: {', '.join(missing)}")
    return found


def parse_visibility_rules(texts: dict[str, str]) -> dict[str, VisibilityRule]:
    rules: dict[str, VisibilityRule] = {}
    for key in ("tweet_rules", "author_rules"):
        path = FILES[key]
        text = texts[key]
        pattern = re.compile(
            r"pub\(super\)\s+const\s+([A-Z0-9_]+)\s*:\s*(?:UserRule|Rule)\s*=\s*Rule\s*\{"
        )
        for match in pattern.finditer(text):
            name = match.group(1)
            if name not in VISIBILITY_RULES:
                continue
            brace = match.end() - 1
            body, _end = _brace_body(text, brace)
            line = text.count("\n", 0, match.start()) + 1
            rule_id = _must_group(r"id:\s*RuleId::([A-Za-z0-9_]+)", body, path, line)
            audience = _must_group(r"audience:\s*([A-Za-z0-9_]+)", body, path, line)
            action = _must_group(r"action:\s*([A-Za-z0-9_]+)", body, path, line)
            when_match = re.search(r"when:\s*(all!\[[\s\S]*?\])\s*,\s*action:", body)
            if not when_match:
                raise ExtractError(f"{path}:{line} {name} is missing a when clause")
            when = _compact(when_match.group(1))
            labels = re.findall(r"(?:SafetyLabelType|AuthorLabel)::([A-Z0-9_]+)", when_match.group(1))
            rules[name] = VisibilityRule(name, rule_id, audience, action, labels, when, path, line)
    missing = [name for name in VISIBILITY_RULES if name not in rules]
    if missing:
        raise ExtractError("missing visibility rules: " + ", ".join(missing))
    return rules


def verify_formulas(texts: dict[str, str]) -> dict[str, Formula]:
    checks = (
        (
            "diversity_multiplier",
            "scoring",
            "(1.0 - floor) * decay_factor.powf(exponent) + floor",
        ),
        (
            "combined",
            "scoring",
            "self.author_diversity * self.oon",
        ),
        (
            "post_fusion_multipliers",
            "scoring",
            "if weights.enable_author_diversity",
        ),
        (
            "oon_applies",
            "scoring",
            "Some(false) => true",
        ),
        (
            "oon_applies_in_network",
            "scoring",
            "weights.oon_rescore_in_network_replies_retweets && (candidate.is_reply || candidate.is_retweet)",
        ),
        (
            "oon_applies_unknown",
            "scoring",
            "None => false",
        ),
        (
            "weighted_terms_completion",
            "scoring",
            "ms > weights.completion_min_video_duration_ms",
        ),
        (
            "weighted_terms_video_continuation",
            "scoring",
            "product(scores.video_open_score, scores.home_video_continuation_secs)",
        ),
        (
            "apply_cold_start_decisions",
            "scoring",
            "effective[index] = effective[index].max(ranked[rank])",
        ),
        (
            "bidirectional_boost_eligible",
            "inputs",
            "!self.is_reply && !self.is_retweet && self.is_mutual_follow_author",
        ),
        (
            "reply_weight_for",
            "weights",
            "self.reply + self.bidirectional_follow_reply_weight_boost",
        ),
        (
            "from_rank_candidate_vqv",
            "proto",
            "ms > min_video_duration_ms",
        ),
        (
            "class_factors",
            "vm_value",
            "factor.is_finite() && factor >= 0.0",
        ),
        (
            "vqv_eligible",
            "candidates_util",
            "count >= MAX_FOLLOWERS_THRESHOLD",
        ),
        (
            "vqv_duration",
            "candidates_util",
            "ms > min_video_duration_ms",
        ),
        (
            "cold_start_base_eligible",
            "cold_start",
            "c.in_reply_to_tweet_id.is_none() && c.retweeted_tweet_id.is_none()",
        ),
        (
            "cold_start_followers",
            "cold_start",
            "(followers as i64) <= follower_cap",
        ),
        (
            "cold_start_age",
            "cold_start",
            "age <= params.max_post_age",
        ),
        (
            "cold_start_impressions",
            "cold_start",
            "imp < params.impression_threshold",
        ),
        (
            "cold_start_position",
            "cold_start",
            "params.max_position_ratio * nonzero as f64",
        ),
        (
            "cold_start_target",
            "cold_start",
            "random_range(lo..hi)",
        ),
        (
            "cold_start_topic",
            "cold_start",
            "query.is_topic_request()",
        ),
        (
            "age_filter",
            "age_filter",
            "age <= max_age",
        ),
        (
            "oon_filter_network",
            "oon_filter",
            "c.in_network == Some(false) && (is_retweet || oon_reply_dropped)",
        ),
        (
            "oon_filter_ancestors",
            "oon_filter",
            "is_reply && c.ancestors.is_empty()",
        ),
        (
            "oon_filter_phoenix",
            "oon_filter",
            "is_phoenix_home_retrieval",
        ),
        (
            "content_dedup_media",
            "dedup",
            "seen_media",
        ),
        (
            "content_dedup_md5",
            "dedup",
            "content_media_md5s",
        ),
        (
            "conversation_dedup",
            "conversation",
            "score > *best_score",
        ),
        (
            "self_tweet",
            "self_tweet",
            "c.author_id != viewer_id",
        ),
    )
    # oon_applies_in_network and oon_applies_unknown are excerpts of oon_applies,
    # not separate functions. Map those names onto the function that holds them.
    fn_for = {
        "oon_applies_in_network": "oon_applies",
        "oon_applies_unknown": "oon_applies",
        "weighted_terms_completion": "weighted_terms",
        "weighted_terms_video_continuation": "weighted_terms",
        "cold_start_followers": "cold_start_base_eligible",
        "cold_start_age": "apply_cold_start",
        "cold_start_impressions": "apply_cold_start",
        "cold_start_position": "apply_cold_start",
        "cold_start_topic": "apply_with_decisions",
        "age_filter": "filter",
        "vqv_duration": "vqv_eligible",
        "oon_filter_network": "filter",
        "oon_filter_ancestors": "filter",
        "oon_filter_phoenix": "filter",
        "content_dedup_media": "apply",
        "content_dedup_md5": "apply",
        "conversation_dedup": "filter",
        "self_tweet": "filter",
        "from_rank_candidate_vqv": "from_rank_candidate",
        "combined": "combined",
    }
    found: dict[str, Formula] = {}
    for name, file_key, excerpt in checks:
        path = FILES[file_key]
        fn_name = fn_for.get(name, name)
        formula = verify_function(texts[file_key], fn_name, excerpt, path)
        found[name] = Formula(name, formula.path, formula.line, formula.excerpt)

    pipeline = texts["pipeline"]
    for needle in (
        "AgeFilter::new(Duration::from_secs(params::MAX_POST_AGE))",
        "Box::new(SelfTweetFilter)",
        "Box::new(OONRetweetReplyFilter)",
        "Box::new(DedupConversationFilter)",
        "author_cold_start",
    ):
        if needle not in pipeline:
            raise ExtractError(
                f"{FILES['pipeline']} no longer contains {needle!r}. "
                "The checker will not report a filter that is not wired."
            )
        line = pipeline.count("\n", 0, pipeline.find(needle)) + 1
        found[f"pipeline:{needle}"] = Formula(needle, FILES["pipeline"], line, needle)
    return found


def _require_catalog(catalog: Catalog) -> None:
    """Touch every value the checker will branch on, so a bad parse fails here."""
    for name in WEIGHT_PARAMS:
        catalog.vm(name)
    for name in (
        "EnableAuthorDiversity",
        "AuthorDiversityDecay",
        "AuthorDiversityFloor",
        "OonWeightFactor",
        "EnableOonRescoreForInNetworkRepliesRetweets",
        "TopicOonWeightFactor",
        "NewUserOonWeightFactor",
        "NewUserAgeThresholdSecs",
        "OonEngagementWeightFactor",
        "OonDwellTimeWeightFactor",
        "InNetworkEngagementWeightFactor",
        "InNetworkDwellTimeWeightFactor",
        "NegativityDemotionEnabled",
        "NegativityDemotionMultiplier",
        "NegativityDemotionOpenLinkRatio",
        "NegativityDemotionRepostLikeRatio",
        "NegativityDemotionMinLikes",
        "NegativityDemotionRequireBoth",
        "NegativityDemotionReferenceSize",
        "ContentDedupEnabled",
        "ContentDedupUseMd5",
        "MinVideoDurationMs",
        "CompletionMinVideoDurationMs",
        "DppEnabled",
        "DppTheta",
        "DppMaxSelectedRank",
    ):
        catalog.vm(name)
    for name in (
        "EnablePhoenixOonReplies",
        "PhoenixOonRepliesRootOnly",
        "EnableViewerColdStart",
        "ColdStartFollowerCap",
        "ColdStartMaxPostAgeSecs",
        "ColdStartImpressionThreshold",
        "ColdStartSlotMin",
        "ColdStartSlotMax",
        "LowImpressionsMaxPositionRatio",
        "EnableColdStartThompsonSampling",
        "ColdStartTsTopK",
        "VMRankerEnableFallback",
        "ExcludeServedTweetIdsDuration",
        "MinVideoDurationMs",
        "CompletionMinVideoDurationMs",
        "PhoenixMoeCodivertViewerIsControl",
        "PhoenixMoeCodivertViewerIsTreatment",
    ):
        catalog.hm(name)
    catalog.const(FILES["hm_config"], "MAX_POST_AGE")
    catalog.const(FILES["hm_config"], "NEW_USER_MIN_FOLLOWING")
    catalog.const(FILES["vm_value"], "NEW_USER_MIN_FOLLOWING")
    catalog.const(FILES["candidates_util"], "MAX_FOLLOWERS_THRESHOLD")
    catalog.clap[(FILES["thunder"], "post_retention_seconds")]
    for name in FALLBACK_FIELDS:
        catalog.fallback[name]
    # The age cap and the VQV follower gate have to be numbers. A raw expression
    # that failed to evaluate must not reach the checker.
    catalog.number(catalog.const(FILES["hm_config"], "MAX_POST_AGE"))
    catalog.number(catalog.const(FILES["candidates_util"], "MAX_FOLLOWERS_THRESHOLD"))
    catalog.number(catalog.vm("OonWeightFactor"))
    catalog.flag(catalog.vm("EnableAuthorDiversity"))
    catalog.flag(catalog.hm("EnablePhoenixOonReplies"))


def _fallback_for_weight(name: str, fallback: dict[str, Sourced]) -> Sourced | None:
    mapping = {
        "VideoContinuationWeight": "video_continuation",
        "UserVideoContinuationWeight": "user_video_continuation",
        "ProfileVisitSecsWeight": "profile_visit_secs",
        "FutureTime5mWeight": "future_time_5m",
        "PostUnexploredIncludeOutOfNetwork": "post_unexplored_include_out_of_network",
    }
    field_name = mapping.get(name)
    if field_name is None:
        return None
    return fallback[field_name]


def _sync_stamp(text: str, path: str) -> Sourced:
    match = re.search(r"last sync\s+(\S+)", text)
    if not match:
        raise ExtractError(f"{path} is missing the feature-switch sync stamp")
    line = text.count("\n", 0, match.start()) + 1
    return Sourced("params_sync", match.group(1), match.group(0), "comment", path, line)


def _interpretation(text: str, path: str) -> Sourced:
    needle = "the weights do not multiply raw engagement counts."
    idx = text.find(needle)
    if idx < 0:
        raise ExtractError(f"{path} is missing the weight-interpretation comment")
    line = text.count("\n", 0, idx) + 1
    return Sourced("weights_interpretation", needle, needle, "comment", path, line)


def _posted_video_label(text: str, path: str) -> Sourced:
    match = re.search(r'"IsPostedVideo"\s*:\s*\[\s*"([^"]+)"', text)
    if not match:
        raise ExtractError(f"{path} is missing the IsPostedVideo label mapping")
    line = text.count("\n", 0, match.start()) + 1
    return Sourced("IsPostedVideo", match.group(1), match.group(0), "label", path, line)


def _retrieval_note(text: str, path: str) -> Sourced | None:
    needle = "posts that people read all the way through"
    idx = text.find(needle)
    if idx < 0:
        return None
    line = text.count("\n", 0, idx) + 1
    return Sourced("retrieval_readthrough", needle, needle, "readme", path, line)


def _extract_fn(text: str, fn_name: str, path: str) -> tuple[int, str]:
    line, body, _start = _extract_fn_span(text, fn_name, path)
    return line, body


def _extract_fn_span(text: str, fn_name: str, path: str) -> tuple[int, str, int]:
    match = re.search(rf"\bfn\s+{re.escape(fn_name)}\b", text)
    if not match:
        raise ExtractError(f"{path} is missing fn {fn_name}")
    brace = text.find("{", match.end())
    if brace < 0:
        raise ExtractError(f"{path} fn {fn_name} is missing a body")
    body, _end = _brace_body(text, brace)
    line = text.count("\n", 0, match.start()) + 1
    return line, body, brace + 1


def _brace_body(text: str, open_index: int) -> tuple[str, int]:
    if text[open_index] != "{":
        raise ExtractError("brace matcher was not parked on '{'")
    depth = 0
    i = open_index
    n = len(text)
    while i < n:
        if text.startswith("//", i):
            i = text.find("\n", i)
            if i < 0:
                break
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : i], i + 1
        i += 1
    raise ExtractError("unclosed function body")


def _parse_literal(raw: str) -> object:
    text = raw.strip()
    if text in ("true", "false"):
        return text == "true"
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return _unescape(text[1:-1])
    if _is_number(text):
        return _parse_number(text)
    if _is_int_expr(text):
        return _eval_int_expr(text, "<literal>", 0)
    return text


def _is_number(text: str) -> bool:
    return re.fullmatch(r"[+-]?[0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:[eE][+-]?[0-9]+)?", text) is not None


def _parse_number(text: str) -> int | float:
    cleaned = text.replace("_", "")
    if re.fullmatch(r"[+-]?\d+", cleaned):
        return int(cleaned)
    return float(cleaned)


def _is_int_expr(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return re.fullmatch(r"[0-9_+\-*/()]+", compact) is not None and any(op in compact for op in "*+/-") or (
        re.fullmatch(r"[0-9_+\-*/()]+", re.sub(r"\s+", "", text)) is not None and "(" in text
    )


def _eval_int_expr(text: str, path: str, line: int) -> int:
    compact = re.sub(r"\s+", "", text).replace("_", "")
    if not re.fullmatch(r"[0-9+\-*/()]+", compact):
        raise ExtractError(f"{path}:{line} unsafe integer expression {text!r}")
    try:
        return _Expr(compact).parse()
    except ExtractError:
        raise
    except Exception as exc:
        raise ExtractError(f"{path}:{line} could not evaluate {text!r}") from exc


class _Expr:
    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def parse(self) -> int:
        value = self._sum()
        if self.i != len(self.text):
            raise ExtractError(f"trailing {self.text[self.i :]!r} in integer expression")
        return value

    def _sum(self) -> int:
        value = self._prod()
        while self.i < len(self.text) and self.text[self.i] in "+-":
            op = self.text[self.i]
            self.i += 1
            rhs = self._prod()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _prod(self) -> int:
        value = self._atom()
        while self.i < len(self.text) and self.text[self.i] in "*/":
            op = self.text[self.i]
            self.i += 1
            rhs = self._atom()
            if op == "*":
                value *= rhs
            else:
                if rhs == 0:
                    raise ExtractError("division by zero in integer expression")
                value //= rhs
        return value

    def _atom(self) -> int:
        if self.i < len(self.text) and self.text[self.i] == "(":
            self.i += 1
            value = self._sum()
            if self.i >= len(self.text) or self.text[self.i] != ")":
                raise ExtractError("unclosed parenthesis in integer expression")
            self.i += 1
            return value
        start = self.i
        if self.i < len(self.text) and self.text[self.i] in "+-":
            self.i += 1
        while self.i < len(self.text) and self.text[self.i].isdigit():
            self.i += 1
        if self.i == start or not any(ch.isdigit() for ch in self.text[start : self.i]):
            raise ExtractError(f"expected an integer at {self.text[self.i :]!r}")
        return int(self.text[start : self.i])


def _unquote(token: str, path: str, line: int) -> str:
    text = token.strip()
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        raise ExtractError(f"{path}:{line} param key is not a string: {token!r}")
    return _unescape(text[1:-1])


def _unescape(text: str) -> str:
    return text.replace(r"\"", '"').replace(r"\\", "\\").replace(r"\n", "\n")


def _compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _boundary_before(text: str, index: int) -> bool:
    if index == 0:
        return True
    ch = text[index - 1]
    return not (ch.isalnum() or ch == "_")


def _must_group(pattern: str, text: str, path: str, line: int) -> str:
    match = re.search(pattern, text)
    if not match:
        raise ExtractError(f"{path}:{line} could not match {pattern}")
    return match.group(1)


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise ExtractError(f"missing source file {rel}")
    return path.read_text(encoding="utf-8")
