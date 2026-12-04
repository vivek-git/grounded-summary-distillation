"""Build a provenance-preserving multi-source research training corpus.

QA labels and RAGTruth candidates supervise rewards/grounding, never teacher
sequence imitation. Only QMSum human summaries are exposed as SFT targets.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

from .data import _base, audit_splits, fingerprint, load_records, longmemeval_oracle, qmsum, ragtruth, validate_record
from .prompting import SYSTEM_PROMPT, render_input

SEED = 1729
MAX_INPUT_CHARS = 24000
MAX_INPUT_WORDS = 4000
LICENSES = {
    "locomo": "CC-BY-NC-4.0", "perltqa": "CC-BY-NC-4.0", "hotpotqa": "CC-BY-SA-4.0",
    "squad_v2": "CC-BY-SA-4.0", "qmsum": "MIT; underlying AMI/ICSI source terms also apply",
    "ragtruth": "MIT annotations/compilation; underlying source terms also apply", "longmemeval": "MIT",
}


def rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def wiki_key(title: str) -> str:
    return "wiki:" + fingerprint(title.replace("_", " ").casefold())


def ordered_group_splits(groups: list[str], validation_count: int, test_count: int = 0) -> dict[str, str]:
    ordered = sorted(set(groups), key=rank)
    if validation_count + test_count >= len(ordered):
        raise ValueError("Insufficient independent source groups")
    return {group: "validation" if i < validation_count else "test" if i < validation_count + test_count else "train"
            for i, group in enumerate(ordered)}


def evidence_span(doc: dict, start: int, end: int) -> dict:
    if not 0 <= start < end <= len(doc["text"]):
        raise ValueError("Evidence span outside source text")
    return {"doc_id": doc["doc_id"], "start": start, "end": end, "quote": doc["text"][start:end]}


def hotpot_rows(raw_rows, split: str, rejected: Counter):
    for raw in raw_rows:
        context = raw["context"]
        entries = list(zip(context["title"], context["sentences"], strict=True)) if isinstance(context, dict) else context
        facts = raw["supporting_facts"]
        pairs = list(zip(facts["title"], facts["sent_id"], strict=True)) if isinstance(facts, dict) else facts
        needed = {title for title, _ in pairs}
        if not needed or len({title for title, _ in entries}) != len(entries):
            rejected["hotpotqa:missing_or_ambiguous_evidence"] += 1
            continue
        documents, spans = [], []
        invalid = False
        for title, sentences in entries:
            if title not in needed:
                continue
            text = "".join(sentences)
            doc = {"doc_id": f"wiki-{fingerprint(title)[:20]}", "timestamp": None, "text": text}
            documents.append(doc)
            offsets = [0]
            for sentence in sentences:
                offsets.append(offsets[-1] + len(sentence))
            for fact_title, sentence_index in pairs:
                if fact_title != title:
                    continue
                if not 0 <= sentence_index < len(sentences) or offsets[sentence_index] == offsets[sentence_index + 1]:
                    invalid = True
                    break
                spans.append(evidence_span(doc, offsets[sentence_index], offsets[sentence_index + 1]))
        if invalid or len(documents) != len(needed):
            rejected["hotpotqa:invalid_support_reference"] += 1
            continue
        key = str(raw.get("id", raw.get("_id")))
        row = _base("hotpotqa", key, split, raw["question"], documents, "oracle_supporting_documents")
        row["eval_metadata"] = {"reference_answer": raw["answer"], "reference_answers": [raw["answer"]],
                                "evidence_spans": spans, "question_type": raw.get("type"),
                                "difficulty": raw.get("level"), "is_abstention": False}
        row["source_group_keys"] = [wiki_key(title) for title in sorted(needed)]
        yield row


def squad_rows(raw: dict, split: str, rejected: Counter):
    for article in raw["data"]:
        title = article["title"]
        for paragraph in article["paragraphs"]:
            text = paragraph["context"]
            doc = {"doc_id": f"paragraph-{fingerprint(text)[:24]}", "timestamp": None, "text": text}
            for qa in paragraph["qas"]:
                impossible = qa.get("is_impossible", False)
                answers, spans = [], []
                invalid = False
                for answer in qa["answers"]:
                    start, value = answer["answer_start"], answer["text"]
                    if not value or text[start:start + len(value)] != value:
                        invalid = True
                        break
                    answers.append(value)
                    spans.append(evidence_span(doc, start, start + len(value)))
                if invalid or (not impossible and not answers) or (impossible and answers):
                    rejected["squad_v2:invalid_answer_annotation"] += 1
                    continue
                row = _base("squad_v2", qa["id"], split, qa["question"], [doc],
                            "provided_negative_context" if impossible else "gold_answer_context")
                row["group_id"] = f"squad_v2:article:{fingerprint(title)}"
                row["source_group_keys"] = [wiki_key(title)]
                row["eval_metadata"] = {"reference_answer": answers[0] if answers else None,
                                        "reference_answers": list(dict.fromkeys(answers)), "evidence_spans": spans,
                                        "is_abstention": impossible, "article_title": title}
                yield row


def locomo_rows(raw_rows: list[dict], rejected: Counter):
    split_map = ordered_group_splits([raw["sample_id"] for raw in raw_rows], 1, 1)
    for raw in raw_rows:
        sample_id, conversation = raw["sample_id"], raw["conversation"]
        documents, dialog_to_session, image_dialogs, turn_ranges = {}, {}, set(), {}
        for key, turns in conversation.items():
            if re.fullmatch(r"session_\d+", key) is None:
                continue
            text_parts = []
            offset = 0
            for turn in turns:
                dia_id = turn["dia_id"]
                line = f'{dia_id} {turn["speaker"]}: {turn["text"]}'
                if text_parts:
                    offset += 1
                turn_ranges[dia_id] = (key, offset, offset + len(line))
                offset += len(line)
                text_parts.append(line)
                dialog_to_session[dia_id] = key
                if turn.get("img_url"):
                    image_dialogs.add(dia_id)
            documents[key] = {"doc_id": key, "timestamp": conversation.get(f"{key}_date_time"),
                              "text": "\n".join(text_parts)}
        for index, qa in enumerate(raw["qa"]):
            if qa.get("category") not in {1, 2, 4}:
                rejected["locomo:open_domain_or_adversarial_category"] += 1
                continue
            refs = list(dict.fromkeys(re.findall(r"D\d+:\d+", json.dumps(qa.get("evidence", [])))))
            if not refs or any(ref not in dialog_to_session for ref in refs):
                rejected["locomo:missing_evidence"] += 1
                continue
            if set(refs) & image_dialogs:
                rejected["locomo:image_evidence"] += 1
                continue
            selected = sorted({dialog_to_session[ref] for ref in refs}, key=lambda key: int(key.split("_")[1]))
            docs = [documents[key] for key in selected]
            row = _base("locomo", f"{sample_id}:{index}", split_map[sample_id], qa["question"], docs, "oracle_evidence_sessions")
            row["group_id"] = f"locomo:{sample_id}"
            row["eval_metadata"] = {"reference_answer": str(qa["answer"]), "reference_answers": [str(qa["answer"])],
                                    "evidence_dialog_ids": refs, "question_type": qa["category"], "is_abstention": False,
                                    "evidence_spans": [evidence_span(documents[key], start, end)
                                                       for ref in refs for key, start, end in [turn_ranges[ref]]],
                                    "images_and_generated_summaries_excluded": True}
            yield row


def walk_questions(value):
    if isinstance(value, dict):
        if "Question" in value and "Answer" in value:
            yield value
        else:
            for child in value.values():
                yield from walk_questions(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_questions(child)


def parse_references(value) -> list[str]:
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            parsed = value
    else:
        parsed = value
    if isinstance(parsed, (list, tuple)):
        return [str(item) for item in parsed]
    return [str(parsed)] if parsed is not None else []


def perltqa_rows(memories: dict, raw_rows: list[dict], rejected: Counter):
    owners = [owner for raw in raw_rows for owner in raw]
    split_map = ordered_group_splits(owners, max(1, len(set(owners)) // 10), max(1, len(set(owners)) // 10))
    for raw in raw_rows:
        for owner, categories in raw.items():
            if owner not in memories:
                rejected["perltqa:missing_person_memory"] += 1
                continue
            memory = memories[owner]
            for category, items in categories.items():
                if category not in {"profile", "social_relationship", "events", "dialogues"}:
                    continue
                for index, qa in enumerate(walk_questions(items)):
                    refs = parse_references(qa.get("Reference Memory"))
                    documents = []
                    invalid = False
                    if category == "profile":
                        if not refs or any(ref not in memory["profile"] for ref in refs):
                            invalid = True
                        else:
                            documents = [{"doc_id": "profile", "timestamp": None,
                                          "text": json.dumps(memory["profile"], ensure_ascii=False, indent=2)}]
                    else:
                        if not isinstance(memory.get(category), dict):
                            rejected["perltqa:unstructured_memory_category"] += 1
                            continue
                        for ref in refs:
                            if ref not in memory.get(category, {}):
                                invalid = True
                                break
                            item = memory[category][ref]
                            timestamp = None
                            if category == "dialogues":
                                contents = item["contents"]
                                if len(contents) == 1:
                                    timestamp = next(iter(contents))
                                lines = [f"[{date}] {line}" for date, turns in contents.items() for line in turns]
                                content = "\n".join(lines)
                            elif category == "events" and isinstance(item, dict) and isinstance(item.get("content"), str):
                                content = item["content"]
                            else:
                                content = json.dumps(item, ensure_ascii=False, indent=2)
                            documents.append({"doc_id": f"{category}:{ref}", "timestamp": timestamp,
                                              "text": f"Memory owner: {owner}\n{content}"})
                    if invalid or not documents or not str(qa.get("Answer", "")).strip():
                        rejected["perltqa:unresolved_reference_or_empty_answer"] += 1
                        continue
                    key = f"{fingerprint(owner)[:20]}:{category}:{index}"
                    row = _base("perltqa", key, split_map[owner], qa["Question"], documents, "oracle_reference_memories")
                    row["group_id"] = f"perltqa:person:{fingerprint(owner)}"
                    row["eval_metadata"] = {"reference_answer": str(qa["Answer"]), "reference_answers": [str(qa["Answer"])],
                                            "memory_type": category, "reference_memory_ids": refs, "is_abstention": False,
                                            "upstream_memory_anchors_unverified": qa.get("Memory Anchors", []),
                                            "upstream_synthetic_qa": True}
                    yield row


def content_keys(row: dict) -> set[str]:
    keys = {"group:" + row["group_id"]}
    keys.update(row.get("source_group_keys", []))
    texts = [doc["text"] for doc in row["documents"]]
    for text in texts + ["\n".join(texts)]:
        if len(" ".join(text.split())) >= 80:
            keys.add("text:" + fingerprint(text))
    return keys


def record_signature(row: dict) -> str:
    return fingerprint(json.dumps([row["query"], sorted(fingerprint(doc["text"]) for doc in row["documents"])], ensure_ascii=False))


def prepare_record(row: dict, source_lock: dict) -> dict:
    validate_record(row)
    dataset = row["dataset"]
    repository_names = {"locomo": "snap-research/locomo", "perltqa": "Elvin-Yiming-Du/PerLTQA",
                        "qmsum": "Yale-LILY/QMSum", "ragtruth": "ParticleMedia/RAGTruth", "squad_v2": "rajpurkar/SQuAD-explorer"}
    if dataset in repository_names:
        upstream = repository_names[dataset]
        revision = source_lock["repositories"][upstream]["revision"]
        url = f"https://github.com/{upstream}"
    else:
        info = source_lock[dataset]
        upstream, revision = info["dataset_id"], info["revision"]
        url = f"https://huggingface.co/datasets/{upstream}"
    row["language"] = "en"
    row["license"] = LICENSES[dataset]
    row["provenance"] = {"upstream": upstream, "revision": revision, "url": url,
                         "upstream_split": row["split"] if dataset not in {"locomo", "perltqa"} else "unsplit_release",
                         "source_record_id": row["example_id"], "collection_seed": SEED,
                         "answer_labels_are_summary_targets": False}
    if dataset == "qmsum":
        signals = ["human_summary_sft", "representation_kd"]
    elif dataset == "ragtruth":
        signals = ["grounding_auxiliary", "representation_kd"]
    elif dataset == "longmemeval":
        signals = ["evaluation_only"]
    else:
        signals = ["qa_reward", "representation_kd"]
    row["training_signals"] = signals
    row["target_provenance"] = row.get("target_provenance") if dataset == "qmsum" else None
    row["reference_summary"] = row.get("reference_summary") if dataset == "qmsum" else None
    prompt = SYSTEM_PROMPT + "\n" + render_input(row)
    row["input_stats"] = {"characters": len(prompt), "utf8_bytes": len(prompt.encode("utf-8")),
                          "whitespace_words": len(prompt.split()), "student_tokens": None}
    return row


def sample_rows(rows: list[dict], n: int, dataset: str) -> list[dict]:
    ordered = sorted(rows, key=lambda row: rank(row["example_id"]))
    n = min(n, len(ordered))
    if dataset == "squad_v2":
        negative = [row for row in ordered if row["eval_metadata"]["is_abstention"]]
        positive = [row for row in ordered if not row["eval_metadata"]["is_abstention"]]
        count_negative = min(len(negative), n // 5)
        result = positive[:n - count_negative] + negative[:count_negative]
        if len(result) < n:
            used = {row["example_id"] for row in result}
            result.extend(row for row in ordered if row["example_id"] not in used)
        return result[:n]
    return ordered[:n]


def dump_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_collection(root: Path, total: int = 20000) -> dict:
    import pyarrow.parquet as parquet

    raw = root / "data/raw/training_sources"
    output = root / "data/processed/mixed20k"
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads((raw / "sources.lock.json").read_text(encoding="utf-8"))
    # Do not retain expiring signed download query strings in the public manifest.
    for metadata in lock["files"].values():
        metadata["resolved_url"] = metadata["resolved_url"].split("?", 1)[0]
    (raw / "sources.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    for relative, metadata in lock["files"].items():
        if file_hash(raw / relative) != metadata["sha256"]:
            raise ValueError(f"Upstream snapshot changed: {relative}")
    rejected = Counter()
    pool = []

    def add(rows):
        for row in rows:
            try:
                prepare_record(row, lock)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Malformed normalized record {row.get('example_id')}: {error}") from error
            pool.append(row)

    print("normalizing memory and summary corpora", flush=True)
    add(locomo_rows(load_records(raw / "locomo/data/locomo10.json"), rejected))
    memories = json.loads((raw / "perltqa/Dataset/en_v2/perltmem_en_v2.json").read_text(encoding="utf-8"))
    add(perltqa_rows(memories, load_records(raw / "perltqa/Dataset/en_v2/perltqa_en_v2.json"), rejected))
    for name, split in [("train", "train"), ("val", "validation"), ("test", "test")]:
        add(qmsum(load_records(raw / f"qmsum/data/ALL/jsonl/{name}.jsonl"), split))
    rag_rows = ragtruth(load_records(raw / "ragtruth/dataset/source_info.jsonl"), load_records(raw / "ragtruth/dataset/response.jsonl"))
    rag_train_groups = sorted([row["group_id"] for row in rag_rows if row["split"] == "train"], key=rank)
    rag_validation_groups = set(rag_train_groups[:max(150, len(rag_train_groups) // 10)])
    for row in rag_rows:
        original_split = row["split"]
        if row["group_id"] in rag_validation_groups:
            row["split"] = "validation"
        prepare_record(row, lock)
        row["provenance"]["upstream_split"] = original_split
        pool.append(row)
    print("normalizing SQuAD v2 and HotpotQA", flush=True)
    for name, split in [("train", "train"), ("dev", "validation")]:
        data = json.loads((raw / f"squad_v2/dataset/{name}-v2.0.json").read_text(encoding="utf-8"))
        add(squad_rows(data, split, rejected))
    for path in sorted((raw / "hotpotqa/distractor").glob("*.parquet")):
        split = "train" if path.name.startswith("train-") else "validation"
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=512):
            add(hotpot_rows(batch.to_pylist(), split, rejected))
    add(longmemeval_oracle(load_records(raw / "longmemeval/longmemeval_oracle.json")))
    available = Counter((row["dataset"], row["split"]) for row in pool)
    print("available", json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(available.items())}), flush=True)

    # Every reserved raw validation/test record contributes exclusion keys, not
    # just the 1,000 development examples ultimately exported.
    reserved_keys = set()
    for row in pool:
        if row["split"] != "train":
            reserved_keys.update(content_keys(row))
    candidates = defaultdict(list)
    seen = set()
    for row in pool:
        if row["split"] != "train":
            continue
        dataset = row["dataset"]
        if dataset == "longmemeval":
            raise AssertionError("LongMemEval entered the training pool")
        if content_keys(row) & reserved_keys:
            rejected[f"{dataset}:reserved_group_or_document_overlap"] += 1
            continue
        if row["input_stats"]["characters"] > MAX_INPUT_CHARS or row["input_stats"]["whitespace_words"] > MAX_INPUT_WORDS:
            rejected[f"{dataset}:input_budget_no_truncation"] += 1
            continue
        signature = record_signature(row)
        if signature in seen:
            rejected[f"{dataset}:duplicate_query_evidence"] += 1
            continue
        seen.add(signature)
        candidates[dataset].append(row)

    train = []
    caps = {"qmsum": 1200, "locomo": 1200, "perltqa": 4000, "ragtruth": 1500}
    for dataset, cap in caps.items():
        train.extend(sample_rows(candidates[dataset], cap, dataset))
    remaining = total - len(train)
    hp_count = (remaining + 1) // 2
    sq_count = remaining - hp_count
    if len(candidates["hotpotqa"]) < hp_count or len(candidates["squad_v2"]) < sq_count:
        raise ValueError("Insufficient deduplicated QA examples for requested mixture")
    train.extend(sample_rows(candidates["hotpotqa"], hp_count, "hotpotqa"))
    train.extend(sample_rows(candidates["squad_v2"], sq_count, "squad_v2"))
    train.sort(key=lambda row: rank("shuffle:" + row["example_id"]))
    if len(train) != total:
        raise AssertionError("Incorrect final training record count")

    validation = []
    val_counts = {"qmsum": 150, "locomo": 100, "perltqa": 200, "ragtruth": 150, "hotpotqa": 200, "squad_v2": 200}
    val_seen = set()
    for dataset, requested in val_counts.items():
        eligible = []
        for row in pool:
            if row["split"] != "validation" or row["dataset"] != dataset:
                continue
            if row["input_stats"]["characters"] > MAX_INPUT_CHARS or row["input_stats"]["whitespace_words"] > MAX_INPUT_WORDS:
                continue
            signature = record_signature(row)
            if signature not in val_seen:
                val_seen.add(signature)
                eligible.append(row)
        if len(eligible) < requested:
            raise ValueError(f"Not enough independent development examples for {dataset}: {len(eligible)}")
        validation.extend(sample_rows(eligible, requested, dataset))
    benchmark = [row for row in pool if row["dataset"] == "longmemeval"]
    report = audit_splits(train + validation + benchmark)
    train_keys = set().union(*(content_keys(row) for row in train))
    if train_keys & reserved_keys:
        raise AssertionError("Reserved content leaked into training")
    summary = {"seed": SEED, "train_records": len(train), "validation_records": len(validation),
               "longmemeval_held_out_records": len(benchmark), "train_by_source": dict(sorted(Counter(r["dataset"] for r in train).items())),
               "validation_by_source": dict(sorted(Counter(r["dataset"] for r in validation).items())),
               "train_by_signal": dict(Counter(signal for row in train for signal in row["training_signals"])),
               "train_unique_source_groups": dict(Counter(dataset for dataset, _ in {(r["dataset"], r["group_id"]) for r in train})),
               "train_abstention_examples": sum(r["eval_metadata"].get("is_abstention", False) for r in train),
               "grounding_candidate_responses": sum(len(r["eval_metadata"].get("candidates", [])) for r in train),
               "records_without_human_summary_targets": sum(r["reference_summary"] is None for r in train),
               "input_limit": {"max_characters": MAX_INPUT_CHARS, "max_whitespace_words": MAX_INPUT_WORDS,
                               "token_counts": "not_measured", "overflow_policy": "exclude_without_truncation"},
               "candidate_train_by_source_after_filters": {k: len(v) for k, v in sorted(candidates.items())},
               "raw_available_by_source_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(available.items())},
               "excluded": dict(sorted(rejected.items())), "audit": report,
               "train_reserved_overlap_keys": 0, "teacher_generated_summary_targets": 0,
               "scope": "research_only_local_collection; source licenses retained", "model_training_run": False}
    paths = {"train": output / "train.jsonl", "validation": output / "validation.jsonl", "longmemeval_test": output / "longmemeval.test.jsonl"}
    for name, rows in [("train", train), ("validation", validation), ("longmemeval_test", benchmark)]:
        dump_jsonl(paths[name], rows)
    (output / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    selection = [{"example_id": row["example_id"], "dataset": row["dataset"], "split": row["split"],
                  "group_id": row["group_id"], "query_evidence_sha256": record_signature(row)}
                 for row in train + validation + benchmark]
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    (output / "reserved.keys.json").write_text(json.dumps(sorted(reserved_keys), indent=2) + "\n", encoding="utf-8")
    (output / "sources.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    license_files = {"locomo": "locomo/LICENSE.txt", "perltqa": "perltqa/LICENSE.txt",
                     "qmsum": "qmsum/LICENSE", "ragtruth": "ragtruth/LICENSE",
                     "squad_repository_code_only": "squad_v2/LICENSE"}
    (output / "licenses").mkdir(exist_ok=True)
    for name, relative in license_files.items():
        shutil.copyfile(raw / relative, output / "licenses" / f"{name}.txt")
    manifest = {"name": "mixed-grounded-summary-20k-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_lock": str((raw / "sources.lock.json").relative_to(root)), "sources": lock,
                "files": {key: {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": file_hash(path)}
                          for key, path in paths.items()}, "statistics": summary,
                "selection_manifest_sha256": file_hash(output / "selection.json"),
                "reserved_keys_sha256": file_hash(output / "reserved.keys.json"),
                "source_lock_sha256": file_hash(output / "sources.lock.json"),
                "build_code_sha256": file_hash(Path(__file__)),
                "training_policy": {"sequence_kd": False, "teacher_generated_targets": False,
                                    "only_human_summary_sft": True, "qa_answers_for_rewards_only": True,
                                    "ragtruth_responses_for_grounding_only": True}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary
