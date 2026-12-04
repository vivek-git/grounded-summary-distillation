"""Causal text-boundary alignment without shared token IDs or vocabularies."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass(frozen=True)
class Anchor:
    requested_byte_end: int
    byte_end: int
    teacher_token_index: int
    student_token_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def char_offsets_to_bytes(text: str, offsets: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """Convert Python character offsets, preserving (0, 0) special-token offsets."""
    boundaries = [0]
    for character in text:
        boundaries.append(boundaries[-1] + len(character.encode("utf-8")))
    result = []
    for start, end in offsets:
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(text):
            raise ValueError("Invalid character offset")
        result.append((boundaries[start], boundaries[end]))
    return result


def common_end_anchors(
    text: str,
    teacher_char_offsets: Sequence[Sequence[int]],
    student_char_offsets: Sequence[Sequence[int]],
    requested_char_ends: Sequence[int],
    max_retreat_bytes: int = 64,
) -> list[Anchor]:
    """Select the last token at a common end, never a token crossing that end.

    Offsets must already reference the same canonical text, with template/pad
    tokens excluded or assigned (0, 0). Returns only unique accepted boundaries.
    Record the missing requested boundaries as dropped anchors in model runs.
    """
    if type(max_retreat_bytes) is not int or max_retreat_bytes < 0:
        raise ValueError("max_retreat_bytes must be a nonnegative integer")
    teacher = char_offsets_to_bytes(text, teacher_char_offsets)
    student = char_offsets_to_bytes(text, student_char_offsets)
    requested = char_offsets_to_bytes(text, [(end, end) for end in requested_char_ends])

    def ends(offsets: list[tuple[int, int]]) -> dict[int, int]:
        found = {}
        last_end = 0
        for index, (start, end) in enumerate(offsets):
            if start == end:
                continue
            if end < last_end:
                raise ValueError("Nonmonotonic canonical token ends")
            found[end] = index  # Byte-fallback subtokens can share a character end.
            last_end = end
        return found

    teacher_ends, student_ends = ends(teacher), ends(student)
    shared = sorted(teacher_ends.keys() & student_ends.keys())
    result = []
    used = set()
    for _, requested_end in requested:
        pos = bisect_right(shared, requested_end) - 1
        if pos < 0:
            continue
        end = shared[pos]
        if requested_end - end > max_retreat_bytes or end in used:
            continue
        used.add(end)
        result.append(Anchor(requested_end, end, teacher_ends[end], student_ends[end]))
    return result
