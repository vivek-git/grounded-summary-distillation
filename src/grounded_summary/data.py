"""Dataset adapters with evaluation labels separated from model input."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable


def fingerprint(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_records(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        result = json.loads(text)
    else:
        result = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(result, list) or any(not isinstance(row, dict) for row in result):
        raise ValueError("Expected a JSON array or JSONL records")
    return result


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    for row in rows:
        validate_record(row)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def validate_record(row: dict) -> None:
    for field in ("example_id", "dataset", "split", "group_id", "query", "evidence_origin"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Missing or empty {field}")
    if row["split"] not in {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    if not isinstance(row.get("documents"), list):
        raise ValueError("documents must be a list")
    ids = set()
    for doc in row["documents"]:
        if not isinstance(doc, dict) or not isinstance(doc.get("doc_id"), str) or not doc["doc_id"]:
            raise ValueError("Each document needs a nonempty doc_id")
        if doc["doc_id"] in ids:
            raise ValueError("Duplicate document ID")
        ids.add(doc["doc_id"])
        if not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise ValueError("Each document needs nonempty text")
    if row.get("reference_summary") is not None and not isinstance(row["reference_summary"], str):
        raise ValueError("reference_summary must be text or null")


def _base(dataset: str, key: str, split: str, query: str, documents: list[dict], origin: str) -> dict:
    return {
        "example_id": f"{dataset}:{key}", "dataset": dataset, "split": split,
        "group_id": f"{dataset}:{key}", "query": query, "as_of": None,
        "evidence_origin": origin, "documents": documents, "reference_summary": None,
        "target_provenance": None, "eval_metadata": {},
    }


def longmemeval_oracle(rows: Iterable[dict]) -> list[dict]:
    result = []
    for raw in rows:
        ids, dates, sessions = raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"]
        if not (len(ids) == len(dates) == len(sessions)):
            raise ValueError("Mismatched LongMemEval session IDs, dates, and contents")
        if not set(raw.get("answer_session_ids", [])).issubset(set(ids)):
            raise ValueError("Oracle record is missing a labeled evidence session")
        documents = []
        evidence_turns = []
        for sid, timestamp, turns in zip(ids, dates, sessions, strict=True):
            documents.append({"doc_id": str(sid), "timestamp": timestamp,
                              "text": "\n".join(f'{turn["role"]}: {turn["content"]}' for turn in turns)})
            evidence_turns.extend({"doc_id": str(sid), "turn_index": i}
                                  for i, turn in enumerate(turns) if turn.get("has_answer") is True)
        row = _base("longmemeval", str(raw["question_id"]), "test", raw["question"], documents, "oracle")
        row["as_of"] = raw.get("question_date")
        row["eval_metadata"] = {
            "reference_answer": raw.get("answer"), "question_type": raw.get("question_type"),
            "answer_session_ids": raw.get("answer_session_ids", []), "evidence_turns": evidence_turns,
            "is_abstention": str(raw["question_id"]).endswith("_abs"),
        }
        validate_record(row)
        result.append(row)
    return result


def ragtruth(sources: Iterable[dict], responses: Iterable[dict]) -> list[dict]:
    source_rows = list(sources)
    lookup = {str(source["source_id"]): source for source in source_rows}
    if len(lookup) != len(source_rows):
        raise ValueError("Duplicate RAGTruth source_id")
    candidates: dict[str, list[dict]] = {}
    response_ids = set()
    for response in responses:
        rid, sid = str(response["id"]), str(response["source_id"])
        if rid in response_ids:
            raise ValueError("Duplicate RAGTruth response ID")
        response_ids.add(rid)
        if sid not in lookup:
            raise ValueError(f"Unmatched RAGTruth response source: {sid}")
        candidates.setdefault(sid, []).append(response)
    result = []
    for sid, source in lookup.items():
        task = source["task_type"]
        if task not in {"QA", "Summary"}:
            continue
        group = candidates.get(sid, [])
        if not group:
            raise ValueError(f"No response/split for RAGTruth source {sid}")
        splits = {candidate["split"] for candidate in group}
        if len(splits) != 1 or not splits.issubset({"train", "test"}):
            raise ValueError(f"Mixed or invalid splits for RAGTruth source {sid}")
        info = source["source_info"]
        query = info["question"] if task == "QA" else "Summarize the supplied news source."
        content = info["passages"] if task == "QA" else info
        if not isinstance(content, str):
            raise ValueError("Expected original RAGTruth source text; no implicit serialization")
        row = _base("ragtruth", sid, next(iter(splits)), query,
                    [{"doc_id": f"source-{sid}", "timestamp": None, "text": content}],
                    "retrieved" if task == "QA" else "supplied_source")
        row["eval_metadata"] = {"task_type": task, "query_focused": task == "QA",
                                "source": source.get("source"), "candidates": group}
        validate_record(row)
        result.append(row)
    return result


def qmsum(rows: Iterable[dict], split: str) -> list[dict]:
    result = []
    for raw in rows:
        transcript = raw["meeting_transcripts"]
        serialized = json.dumps(transcript, sort_keys=True, ensure_ascii=False)
        meeting_key = fingerprint(serialized)
        for index, item in enumerate(raw["specific_query_list"]):
            intervals = item["relevant_text_span"]
            if not intervals:
                raise ValueError("QMSum specific query has no oracle spans")
            selected = set()
            for start, end in intervals:
                start, end = int(start), int(end)
                if not 0 <= start <= end < len(transcript):
                    raise ValueError("QMSum utterance interval outside transcript")
                selected.update(range(start, end + 1))
            documents = [{"doc_id": f"utterance-{i}", "timestamp": None,
                          "text": f'{transcript[i]["speaker"]}: {transcript[i]["content"]}'}
                         for i in sorted(selected)]
            row = _base("qmsum", f"{meeting_key}:{index}", split, item["query"], documents, "oracle")
            row["group_id"] = f"qmsum:{meeting_key}"
            row["reference_summary"] = item["answer"]
            row["target_provenance"] = {"kind": "human", "source": "qmsum", "citation_labels": False}
            row["eval_metadata"] = {"utterance_ranges": intervals, "meeting_fingerprint": meeting_key}
            validate_record(row)
            result.append(row)
    return result


def audit_splits(rows: Iterable[dict], min_document_chars: int = 80) -> dict:
    """Reject overlaps; short stock utterances are not treated as document leakage."""
    ids = set()
    groups: dict[str, str] = {}
    contents: dict[str, str] = {}
    counts: dict[str, int] = {}
    for row in rows:
        validate_record(row)
        key, split = row["example_id"], row["split"]
        if key in ids:
            raise ValueError(f"Duplicate example: {key}")
        ids.add(key)
        if row["group_id"] in groups and groups[row["group_id"]] != split:
            raise ValueError(f"Group leakage: {row['group_id']}")
        groups[row["group_id"]] = split
        texts = [doc["text"] for doc in row["documents"]]
        texts.append("\n".join(texts))
        for text in texts:
            if len(re.sub(r"\s+", " ", text).strip()) < min_document_chars:
                continue
            digest = fingerprint(text)
            if digest in contents and contents[digest] != split:
                raise ValueError(f"Document leakage across splits: {key}")
            contents[digest] = split
        counts[split] = counts.get(split, 0) + 1
    return {"examples": len(ids), "groups": len(groups), "split_counts": counts,
            "document_hash_min_chars": min_document_chars}
