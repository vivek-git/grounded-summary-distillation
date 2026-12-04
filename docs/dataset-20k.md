# Mixed grounded-summary training collection, version 1

The local corpus contains **20,000 training query–evidence records**, **1,000 validation records**, and all **500 LongMemEval-oracle cases reserved for evaluation**. The files are downloaded and normalized, not just a proposed mixture. No model inference or training was used to build them.

| Source | Train records | Validation records | Supervision |
| --- | ---: | ---: | --- |
| HotpotQA | 6,438 | 200 | Multi-document QA rewards; exact supporting-sentence spans |
| SQuAD v2 | 6,438 | 200 | Extractive QA rewards; 1,287 training abstention cases |
| PerLTQA, corrected English v2 | 4,000 | 200 | Personal-memory QA rewards with linked reference memories |
| RAGTruth, QA and Summary | 1,468 | 150 | Grounding annotations; 8,808 candidate responses within the training records |
| QMSum, specific queries | 987 | 150 | Human-written query-focused summary targets |
| LoCoMo, text-supported categories 1/2/4 | 669 | 100 | Conversation-memory QA rewards with oracle evidence sessions |
| **Total** | **20,000** | **1,000** | Representation KD can use every training input |

The 20,000 records are distinct query–evidence combinations, **not 20,000 human-written summaries or 20,000 independent conversations**. QMSum supplies 987 human summary targets. The remaining 19,013 records have `reference_summary: null` and are labeled for QA rewards or grounding supervision. Existing machine-generated answers, summaries, observations, and RAGTruth responses are not generator-imitation targets. Upstream PerLTQA QA labels are synthetic and retained as reward labels, not described as human-authored summaries.

## Files

All output paths below are relative to the project root:

- `data/processed/mixed20k/train.jsonl`: shuffled training corpus.
- `data/processed/mixed20k/validation.jsonl`: 1,000 development records, separate from the training count.
- `data/processed/mixed20k/longmemeval.test.jsonl`: the complete 500-case evaluation benchmark.
- `data/processed/mixed20k/manifest.json`: immutable upstream revisions, source file hashes, output hashes, policy, and mixture statistics.
- `data/processed/mixed20k/selection.json`: exact source IDs, partition membership, and query/evidence fingerprints.
- `data/processed/mixed20k/reserved.keys.json`: all reserved group, Wikipedia-article, and document hash keys used to exclude training overlap.
- `data/processed/mixed20k/stats.json` and `audit.json`: filtering counts and saved-file audit results.
- `data/processed/mixed20k/sources.lock.json` and `licenses/`: upstream snapshot metadata and available license texts.
- `artifacts/mixed-grounded-summary-20k-v1.zip`: portable dataset package, including the data card and licenses.

Raw downloads remain under `data/raw/training_sources/`; they are not included in the portable dataset package. These and the processed data remain ignored by Git.

## Record and training contract

Each record preserves the established query/documents/as-of schema, with additional `provenance`, `license`, `language`, `training_signals`, `source_group_keys`, and `input_stats` fields. Evidence and answer labels are retained under `eval_metadata`; only query, as-of time, word budget, and document text enter the prompt allowlist.

| Training signal | Records | Allowed use |
| --- | ---: | --- |
| `representation_kd` | 20,000 | Compare teacher/student hidden representations at shared text boundaries |
| `qa_reward` | 17,545 | Score whether a frozen downstream reader can recover the reference answer from a student summary |
| `grounding_auxiliary` | 1,468 | Learn or calibrate grounding judgments from annotated candidate responses |
| `human_summary_sft` | 987 | Supervise summary content using independently human-authored references |

These signal counts overlap. Do not concatenate benchmark answers or candidate responses into the summary-target column. The collection has no teacher-generated summary targets and is compatible with the no-sequence-KD policy. Trainer integration still needs per-record loss routing.

QMSum references do not contain our claim/citation JSON format. Supporting spans from QA datasets are evidence annotations, not claim-to-citation labels for newly generated summaries. Citation annotation and semantic grounding evaluation remain separate work.

## Selection and evidence construction

The deterministic collection seed is **1729**. QMSum uses its official training partition and specific queries with annotated utterance ranges. PerLTQA uses the corrected English `en_v2` release and resolves `Reference Memory` IDs against the matching owner's profile, relationships, events, or dialogue memories. LoCoMo uses the supplied evidence dialog IDs to select complete evidence sessions, preserving their timestamps. Image-evidence cases and open-domain/adversarial categories are excluded.

HotpotQA retains the complete paragraphs for gold supporting titles and excludes distractors. Its supporting sentence offsets are reconstructed and checked. SQuAD v2 retains the provided context and verifies each answer substring; impossible questions remain negative-context examples, without treating their plausible distractor answers as gold. RAGTruth QA retains retrieved passage bundles; its Summary subset retains supplied news text and uses a generic summarization query. Those records retain their true evidence origin and are not relabeled as oracle memory examples.

All available qualifying QMSum and LoCoMo training cases are prioritized. PerLTQA is capped at 4,000, RAGTruth at 1,500, and the remaining places are evenly split between HotpotQA and SQuAD v2. SQuAD sampling targets 20% abstention examples within that source. There is no duplication, oversampling, teacher generation, or synthetic padding to reach 20,000.

## Splits and exclusions

- LongMemEval is never used for training or development selection. All its cases contribute exclusion keys and are exported as test-only.
- Official QMSum and RAGTruth test records and the full official HotpotQA/SQuAD development pools are reserved, including records not selected into the exported 1,000-case validation set.
- RAGTruth reserves 163 official training source groups for development. All six model responses for a source remain together.
- LoCoMo reserves one complete conversation for validation and one for an auxiliary test group; eight conversations supply training. PerLTQA assigns complete owner groups to train, validation, or reserved test groups by deterministic hashing. Counts in the audit show only 25 PerLTQA training owners and eight LoCoMo training conversations, so those records are correlated.
- Training records are excluded if any reserved source group, normalized document hash, or normalized Wikipedia article title matches. Document hashing uses an 80-character threshold to avoid grouping all meetings by short stock utterances. Exact query–evidence duplicates within training are removed.
- Inputs above 24,000 rendered characters or 4,000 whitespace words are excluded, not truncated. Student-token counts have not yet been measured; these limits do not guarantee an 8,192-token fit for every tokenizer.

The resulting build excludes 19,972 HotpotQA and 9,238 SQuAD training candidates due to reserved group/article/document overlaps. It also excludes 108 oversized QMSum examples and cases with missing, invalid, or image-dependent evidence. Detailed counts are in `stats.json`. Exact-match and group audits cannot establish the absence of semantic near duplicates or model pretraining contamination. Upstream semantic annotation correctness has not been independently judged.

Because LoCoMo and PerLTQA are training sources, scores on their complete public benchmarks would not be clean held-out results for this model. Use the reserved local groups or a new independent evaluation corpus; LongMemEval remains fully held out.

## Sources and license scope

| Dataset | Official source | Dataset terms retained |
| --- | --- | --- |
| LoCoMo | https://github.com/snap-research/locomo | CC BY-NC 4.0 |
| PerLTQA | https://github.com/Elvin-Yiming-Du/PerLTQA | CC BY-NC 4.0 |
| HotpotQA | https://huggingface.co/datasets/hotpotqa/hotpot_qa and https://hotpotqa.github.io/ | CC BY-SA 4.0 |
| SQuAD v2 | https://rajpurkar.github.io/SQuAD-explorer/ | CC BY-SA 4.0 for data; repository code license is separate |
| QMSum | https://github.com/Yale-LILY/QMSum | Repository MIT; underlying meeting-corpus terms also apply |
| RAGTruth | https://github.com/ParticleMedia/RAGTruth | MIT annotations/compilation; underlying source text retains its terms |
| LongMemEval, evaluation only | https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned | MIT |

This combined local collection is for **non-commercial research** because it includes LoCoMo and PerLTQA. It is not assigned a blanket MIT or Apache license, and it has not been published remotely. Attribution belongs to the original dataset authors; see the original repositories and papers linked from them. The copied SQuAD repository code license does not replace the data's CC BY-SA terms.

## Reproduce and audit

The raw lock pins GitHub and Hugging Face commit revisions and records every downloaded file's SHA-256. The original HotpotQA host failed DNS resolution, so the official Hugging Face distractor Parquet release is used. No third-party data mirror is substituted.

```powershell
.\.venv-data\Scripts\python.exe -m pip install pyarrow
python scripts/fetch_training_sources.py
.\.venv-data\Scripts\python.exe scripts/build_training_collection.py
.\.venv-data\Scripts\python.exe scripts/audit_training_collection.py
.\.venv-data\Scripts\python.exe scripts/verify.py
```

The collection environment used Python 3.12.14 and PyArrow 26.0.1. NumPy is used by the existing numerical tests; the collection builder itself only adds PyArrow. Downloading requires network permission. Once the locked source files exist, building and auditing run offline. Rebuilding preserves record selection and corpus bytes; the manifest's creation timestamp changes.
