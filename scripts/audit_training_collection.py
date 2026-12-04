"""Audit saved corpus files and policies independently of the collection run."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grounded_summary.collection import content_keys, file_hash, record_signature
from grounded_summary.data import audit_splits, load_records
from grounded_summary.policy import human_training_target
from grounded_summary.prompting import render_input


def main():
    if not __debug__:
        raise RuntimeError("Run audits without Python -O so validation assertions remain enabled")
    output = ROOT / "data/processed/mixed20k"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for name, metadata in manifest["files"].items():
        path = ROOT / metadata["path"]
        assert file_hash(path) == metadata["sha256"], f"File checksum mismatch: {name}"
    for file_name, key in [("selection.json", "selection_manifest_sha256"), ("reserved.keys.json", "reserved_keys_sha256"),
                           ("sources.lock.json", "source_lock_sha256")]:
        assert file_hash(output / file_name) == manifest[key], f"Metadata checksum mismatch: {file_name}"
    train = load_records(output / "train.jsonl")
    validation = load_records(output / "validation.jsonl")
    benchmark = load_records(output / "longmemeval.test.jsonl")
    assert len(train) == 20000 and len(validation) == 1000 and len(benchmark) == 500
    assert all(row["split"] == "train" and row["dataset"] != "longmemeval" for row in train)
    reserved = set(json.loads((output / "reserved.keys.json").read_text(encoding="utf-8")))
    signatures, valid_spans, human_targets, candidates = set(), 0, 0, 0
    for row in train:
        signature = record_signature(row)
        assert signature not in signatures, f"Duplicate query/evidence: {row['example_id']}"
        signatures.add(signature)
        assert not content_keys(row) & reserved, f"Reserved data overlap: {row['example_id']}"
        documents = {doc["doc_id"]: doc["text"] for doc in row["documents"]}
        for span in row["eval_metadata"].get("evidence_spans", []):
            assert documents[span["doc_id"]][span["start"]:span["end"]] == span["quote"]
            valid_spans += 1
        payload = json.loads(render_input(row))
        assert set(payload) == {"query", "as_of", "word_budget", "documents"}
        assert all(set(doc) == {"doc_id", "timestamp", "text"} for doc in payload["documents"])
        if "human_summary_sft" in row["training_signals"]:
            assert row["dataset"] == "qmsum"
            assert human_training_target(row) == row["reference_summary"]
            human_targets += 1
        else:
            assert row["reference_summary"] is None and row["target_provenance"] is None
            try:
                human_training_target(row)
            except ValueError:
                pass
            else:
                raise AssertionError("Non-summary record exposed as a summary target")
        candidates += len(row["eval_metadata"].get("candidates", []))
    split_report = audit_splits(train + validation + benchmark)
    result = {"audit_passed": True, "train_records": len(train), "validation_records": len(validation),
              "held_out_longmemeval_records": len(benchmark), "distinct_query_evidence_records": len(signatures),
              "source_counts": dict(sorted(Counter(row["dataset"] for row in train).items())),
              "verified_evidence_spans": valid_spans, "human_summary_targets": human_targets,
              "grounding_candidate_responses": candidates, "teacher_generated_summary_targets": 0,
              "reserved_overlap_keys": 0, "split_audit": split_report,
              "semantic_annotation_correctness": "upstream_labels_preserved_not_independently_judged"}
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
