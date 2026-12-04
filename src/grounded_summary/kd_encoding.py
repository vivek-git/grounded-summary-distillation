"""Align native chat tokenizations through exact shared text boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .alignment import common_end_anchors
from .policy import human_training_target
from .prompting import render_input

CONTENT_SYSTEM = (
    "Write a concise summary focused on the query using only the supplied documents. "
    "Preserve dates, corrections, speaker attribution and uncertainty. Do not invent facts. "
    "If the documents cannot support an answer, say that the supplied evidence is insufficient. "
    "Return only the summary text."
)


def segment_offsets(rendered: str, segment: str, offsets: list[tuple[int, int]], start: int | None = None) -> list[tuple[int, int]]:
    if not segment or (start is None and rendered.count(segment) != 1):
        raise ValueError("Canonical segment must occur exactly once in the native chat template")
    start = rendered.index(segment) if start is None else start
    if rendered[start:start + len(segment)] != segment:
        raise ValueError("Explicit segment offset does not match its text")
    end = start + len(segment)
    return [(a - start, b - start) if start <= a < b <= end else (0, 0) for a, b in offsets]


def requested_boundaries(segment: str, limit: int) -> list[int]:
    # JSON text is itself canonical; punctuation and line boundaries are only
    # candidate anchors. Both tokenizations must end at the same raw byte end.
    candidates = sorted(set([m.end() for m in re.finditer(r"[.!?](?=\s|[\"\\])|\n", segment)] + [len(segment)]))
    if len(candidates) <= limit:
        return candidates
    positions = {round(i * (len(candidates) - 1) / (limit - 1)) for i in range(limit)}
    return [candidates[i] for i in sorted(positions)]


def content_boundaries(row: dict, prompt: str, limit: int) -> list[int]:
    """Choose query/evidence-text ends, excluding JSON field names and metadata."""
    candidates, query_ends = set(), set()
    for index, text in enumerate([row["query"]] + [doc["text"] for doc in row["documents"]]):
        literal = json.dumps(text, ensure_ascii=False)
        search_start = 0
        while (position := prompt.find(literal, search_start)) >= 0:
            interior = literal[1:-1]
            ends = requested_boundaries(interior, max(limit, 2))
            candidates.update(position + 1 + end for end in ends)
            if index == 0:
                query_ends.add(position + len(literal) - 1)
            search_start = position + len(literal)
    ordered = sorted(candidates - query_ends)
    remaining = max(0, limit - len(query_ends))
    if remaining and len(ordered) > remaining:
        positions = {round(i * (len(ordered) - 1) / max(remaining - 1, 1)) for i in range(remaining)}
        ordered = [ordered[i] for i in sorted(positions)]
    elif remaining == 0:
        ordered = []
    return sorted(query_ends | set(ordered))[:limit]


def load_tokenizer(snapshot: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with character offsets is required")
    template = snapshot / "chat_template.jinja"
    if template.exists():
        tokenizer.chat_template = template.read_text(encoding="utf-8")
    if not tokenizer.chat_template:
        raise ValueError("Missing native chat template")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def encode_native(tokenizer, prompt: str, target: str | None):
    messages = [{"role": "system", "content": CONTENT_SYSTEM}, {"role": "user", "content": prompt}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=target is None, enable_thinking=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(map(int, pair)) for pair in encoded["offset_mapping"]]
    target_positions = []
    target_start = None
    if target is not None:
        # A short human reference can also occur verbatim inside the evidence.
        # Locate the assistant occurrence after the complete canonical user input.
        start = rendered.rfind(target)
        prompt_end = rendered.index(prompt) + len(prompt)
        if start < prompt_end:
            raise ValueError("Could not locate human summary in the assistant turn")
        target_start = start
        end = start + len(target)
        target_positions = [i for i, (a, b) in enumerate(offsets) if start <= a < b <= end and i > 0]
        # Learn the native end-of-turn marker after the independently human text.
        after = next((i for i, (a, b) in enumerate(offsets) if a >= end and b > a), None)
        if after is not None and encoded["input_ids"][after] in tokenizer.all_special_ids:
            target_positions.append(after)
    return {"input_ids": encoded["input_ids"], "rendered": rendered, "offsets": offsets,
            "human_target_positions": target_positions, "target_start": target_start}


def encode_pair(row: dict, teacher_tokenizer, student_tokenizer, config: dict) -> dict:
    prompt = render_input(row)
    target = None
    if "human_summary_sft" in row.get("training_signals", []):
        if row["dataset"] != "qmsum":
            raise ValueError("Unexpected human-summary source")
        if row["split"] == "train":
            target = human_training_target(row)
        elif row["split"] == "validation":
            if (row.get("target_provenance") or {}).get("kind") != "human" or not isinstance(row.get("reference_summary"), str) or not row["reference_summary"].strip():
                raise ValueError("Validation reference is not independently human-authored")
            target = row["reference_summary"]
        else:
            raise ValueError("Test examples are forbidden in this training runner")
    outer_whitespace_trimmed = target is not None and target != target.strip()
    if target is not None:
        # Both native chat templates trim assistant content. Record the
        # whitespace-only normalization instead of rejecting these references.
        target = target.strip()
    teacher = encode_native(teacher_tokenizer, prompt, target)
    student = encode_native(student_tokenizer, prompt, target)
    limit = config["max_tokens_each_model"]
    if max(len(teacher["input_ids"]), len(student["input_ids"])) > limit:
        raise OverflowError("Native-tokenized example exceeds the pilot budget; no truncation")
    anchors = []
    for zone, segment in [("input", prompt), ("human_summary", target)]:
        if segment is None:
            continue
        teacher_offsets = segment_offsets(teacher["rendered"], segment, teacher["offsets"], teacher["target_start"] if zone == "human_summary" else None)
        student_offsets = segment_offsets(student["rendered"], segment, student["offsets"], student["target_start"] if zone == "human_summary" else None)
        requested = content_boundaries(row, prompt, config["anchors_per_segment"]) if zone == "input" else requested_boundaries(segment, config["anchors_per_segment"])
        for anchor in common_end_anchors(segment, teacher_offsets, student_offsets, requested, config["max_retreat_bytes"]):
            anchors.append({**anchor.to_dict(), "zone": zone})
    if len(anchors) < 2:
        raise ValueError("Insufficient common text boundaries")
    return {"example_id": row["example_id"], "dataset": row["dataset"], "split": row["split"], "group_id": row["group_id"],
            "teacher_ids": teacher["input_ids"], "student_ids": student["input_ids"], "anchors": anchors,
            "human_target_positions": student["human_target_positions"],
            "teacher_prompt_sha256": hashlib.sha256(teacher["rendered"].encode()).hexdigest(),
            "student_prompt_sha256": hashlib.sha256(student["rendered"].encode()).hexdigest(),
            "human_summary_target": target is not None, "human_reference_outer_whitespace_trimmed": outer_whitespace_trimmed,
            "summary_format": config.get("summary_format", "plain_text_content_pilot")}


def cache_key(example_id: str) -> str:
    return hashlib.sha256(example_id.encode()).hexdigest()
