# Data contract

Canonical examples are JSONL records. `query`, `as_of`, and `documents` are the only example fields used by `render_input`. Answer/evidence labels, candidate responses, human summaries, and provenance stay outside prompts.

```json
{
  "example_id": "dataset:unique-id",
  "dataset": "longmemeval",
  "split": "test",
  "group_id": "dataset:source-group",
  "query": "What is the current launch date?",
  "as_of": "2026-03-03",
  "evidence_origin": "oracle",
  "documents": [
    {"doc_id": "s1", "timestamp": "2026-03-01", "text": "user: The launch moved to March 20."}
  ],
  "reference_summary": null,
  "target_provenance": null,
  "eval_metadata": {"reference_answer": "March 20"}
}
```

`group_id` keeps related queries together. The leakage audit hashes documents and evidence bundles with at least 80 normalized characters across all loaded splits; shorter stock utterances are excluded from content matching to avoid rejecting every meeting containing “Thank you.” Group checks still apply to all records. Do not use dataset-specific IDs alone as protection. Evidence metadata is accepted by adapters only; production input should use the same fields with `evidence_origin: retrieved` and a frozen upstream retrieval manifest.

Generated output uses a claim list so every sentence is auditable. The displayed summary concatenates claim text; no untracked prose field is allowed.

```json
{
  "abstain": false,
  "claims": [
    {
      "text": "As of March 3, the launch is scheduled for March 20.",
      "citations": [{"doc_id": "s1", "start": 6, "end": 34, "quote": "The launch moved to March 20."}]
    }
  ]
}
```

Citation offsets are zero-based, end-exclusive **Python Unicode character offsets into document text**, not bytes or tokens. Representation alignment uses UTF-8 byte boundaries instead; explicitly convert with `char_offsets_to_bytes`. Do not normalize or trim document text after assigning offsets. Multiple citations may support one claim; their semantic entailment requires an independent evaluator.

An abstention has `abstain: true` and an empty claim list. Partial answers contain supported claims and are evaluated for omitted facts separately; do not make unsupported claims to fill a length budget. Prompts request dates, source provenance, and explicit recognition of updates. Structural validation checks quote equality, range validity, and citation presence only. It does not verify factual support, currentness, relevance, completeness, or whether abstention was appropriate.

RAGTruth adapters retain original responses/labels under `eval_metadata.candidates`. Summary sources become a generic summarization query and are labeled `query_focused: false`; QA uses the original question. QA passage bundles are retained verbatim as one document to preserve source text, rather than inventing passage boundaries. Data2txt is excluded from this initial study. Candidate labels, including `implicit_true`, are preserved unchanged. Official response splits must agree within each source group; a mixed group is rejected.

QMSum adapter uses specific queries and includes the union of annotated relevant utterance indices, treating interval ends as inclusive. It preserves each selected utterance as a document. All queries from a meeting share a group derived from the complete transcript. Human reference summaries have `target_provenance.kind: human`; they have no invented citation labels.
