"""Human-readable rendering. JSON output is the check/catalog dict itself."""

from __future__ import annotations

import textwrap

from post_checker.extract import Catalog


def fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-") else "0"
    return str(value)


def render_params(catalog: Catalog) -> str:
    public = catalog.as_public()
    lines = [
        "post-checker params",
        "Values are read from this checkout. Paths are the files that held them.",
        "",
    ]
    for path, stamp in public["params_sync"].items():
        lines.append(f"sync {stamp['value']}  {path}:{stamp['line']}")
    lines.append("")
    lines.append(public["weights_interpretation"]["value"])
    lines.append(
        f"  {public['weights_interpretation']['path']}:{public['weights_interpretation']['line']}"
    )
    lines.append(
        f"IsPostedVideo label: {public['posted_video_label']['value']}  "
        f"{public['posted_video_label']['path']}:{public['posted_video_label']['line']}"
    )
    if public["retrieval_note"]:
        note = public["retrieval_note"]
        lines.append(f"retrieval: {note['value']}  {note['path']}:{note['line']}")
    lines.append("")
    for group, items in public["groups"].items():
        lines.append(f"[{group}]")
        if group == "verified_formulas":
            for item in items:
                lines.append(f"  {item['name']}  {item['path']}:{item['line']}")
                lines.append(f"    {item['excerpt']}")
            lines.append("")
            continue
        if group == "visibility_rules":
            for item in items:
                labels = ",".join(item["labels"]) or "-"
                lines.append(
                    f"  {item['const']}  audience={item['audience']} action={item['action']} "
                    f"labels={labels}  {item['path']}:{item['line']}"
                )
                lines.append(f"    {item['when']}")
            lines.append("")
            continue
        if group == "weights":
            for item in items:
                extra = ""
                home = item.get("home_mixer_param")
                if home:
                    flag = "match" if home["match"] else "MISMATCH"
                    extra = f"  home-mixer {flag} {fmt(home['value'])} {home['path']}:{home['line']}"
                fallback = item.get("home_mixer_fallback_literal")
                if fallback:
                    extra += (
                        f"  fallback literal {fmt(fallback['value'])} "
                        f"{fallback['path']}:{fallback['line']}"
                    )
                key = f"  {item['key']}" if item.get("key") else ""
                lines.append(
                    f"  {item['name']} = {fmt(item['value'])}  {item['path']}:{item['line']}{key}{extra}"
                )
            lines.append("")
            continue
        for item in items:
            key = f"  {item['key']}" if item.get("key") else ""
            note = f"  ({item['note']})" if item.get("note") else ""
            lines.append(
                f"  {item['name']} = {fmt(item['value'])}  {item['path']}:{item['line']}{key}{note}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_check(result: dict) -> str:
    lines = ["post-checker", _sync_line(result), ""]
    path = result["scoring_path"]
    lines.append(
        f"scoring path: {path['name']}  VMRankerEnableFallback={fmt(path['fallback_enabled'])}  "
        f"{path['source']['path']}:{path['source']['line']}"
    )
    lines.append(result["weights_interpretation"]["value"])
    lines.append(result["viewer_assumption"]["note"])
    lines.append("")
    batch = result["batch"]
    if batch["count"] > 1:
        lines.append(f"batch: {batch['count']} drafts")
        lines.append("")
    for draft in result["drafts"]:
        lines.extend(_render_draft(draft))
        lines.append("")
    lines.append("not evaluated:")
    for item in result["unevaluable"]:
        lines.append(f"  - {item['name']}: {item['reason']}")
    return "\n".join(lines).rstrip() + "\n"


def _render_draft(draft: dict) -> list[str]:
    lines = [f"[{draft['id']}] {draft['post_type']}", f"verdict: {draft['verdict']}"]
    if draft["assumptions"]:
        lines.append("assumptions:")
        for item in draft["assumptions"]:
            lines.append(f"  - {item}")
    diversity = draft["author_diversity"]
    lines.append(
        f"author diversity: k={diversity['k']} factor={fmt(diversity['factor'])} "
        f"decay={fmt(diversity['decay'])} floor={fmt(diversity['floor'])} "
        f"enabled={fmt(diversity['enabled'])} ({diversity['k_source']})"
    )
    lines.append(f"  {diversity['formula']['path']}:{diversity['formula']['line']}")
    reply = draft["reply_term_weight"]
    applies = "viewer-dependent" if reply["applies"] is None else fmt(reply["applies"])
    lines.append(
        f"reply term weight: base {fmt(reply['base'])}, "
        f"mutual original/quote {fmt(reply['mutual_weight'])}, "
        f"this draft {applies} ({reply['reason']})"
    )
    for name, label in (("followers", "followers"), ("non_followers", "non-followers")):
        audience = draft["audiences"][name]
        lines.append(
            f"{label}: combined x{fmt(audience['combined_multiplier'])} "
            f"(diversity {fmt(audience['author_diversity'])} * oon {fmt(audience['oon_multiplier'])})"
        )
        for item in audience["filters"]:
            src = item["source"]
            lines.append(
                f"  {item['name']}: {item['verdict']}  {item['reason']}  {src['path']}:{src['line']}"
            )
    cold = draft["cold_start"]
    lines.append(f"cold start: {cold['status']}  viewer arm {cold['viewer_arm']}")
    for item in cold["passed"]:
        lines.append(f"  pass  {item['detail']}")
    for item in cold["ineligible"]:
        lines.append(f"  fail  {item}")
    for item in cold["unknown"]:
        lines.append(f"  unknown  {item}")
    for item in cold["runtime"]:
        lines.append(f"  runtime  {item}")
    video = draft["video"]
    if not video.get("present"):
        lines.append("video: none")
    else:
        lines.append(
            f"video: {video['duration_ms']} ms  "
            f"vqv length {'pass' if video['vqv_length_eligible'] else 'fail'} "
            f"(> {video['min_video_duration_ms']}, weight {fmt(video['vqv_weight'])})  "
            f"completion length {'pass' if video['completion_length_eligible'] else 'fail'} "
            f"(> {video['completion_min_video_duration_ms']}, weight {fmt(video['completion_weight'])})"
        )
        lines.append(
            f"  watch time: VideoContinuationWeight {fmt(video['video_continuation_weight'])}, "
            f"NotDwelledWeight {fmt(video['not_dwelled_weight'])}"
        )
    lines.append("negative-signal weights:")
    for item in draft["negative_signals"]["weights"]:
        lines.append(f"  {item['name']} {fmt(item['value'])}  {item['path']}:{item['line']}")
    demotion = draft["negative_signals"]["negativity_demotion_enabled"]
    lines.append(f"  NegativityDemotionEnabled {fmt(demotion['value'])}  {demotion['path']}:{demotion['line']}")
    if draft["text_flags"]:
        lines.append("text flags (checker heuristics, not repo matchers):")
        for flag in draft["text_flags"]:
            lines.append(f"  - {flag['id']}: {flag['summary']}")
    if draft["recommendations"]:
        lines.append("recommendations:")
        for index, rec in enumerate(draft["recommendations"], start=1):
            src = rec["source"]
            wrapped = textwrap.fill(
                f"{index}. [{rec['severity']}] {rec['text']} ({src['path']}:{src['line']})",
                width=88,
                subsequent_indent="   ",
            )
            lines.append(wrapped)
    else:
        lines.append("recommendations: none")
    for note in draft["notes"]:
        lines.append(f"note: {note['text']}")
    return lines


def _sync_line(result: dict) -> str:
    parts = [f"{path} {value}" for path, value in result["params_sync"].items()]
    return "params sync: " + " | ".join(parts)
