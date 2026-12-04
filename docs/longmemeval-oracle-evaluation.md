# LongMemEval-oracle evaluation

The fixed epoch-2 full-training adapter is evaluated against unchanged Qwen3-0.6B on all **500 cleaned LongMemEval-oracle cases**, including **30 abstention cases**. The checkpoint was selected on QMSum validation NLL before this test; no test examples are used for training, map fitting, prompt choice, or checkpoint selection.

Both conditions generate query-focused summary text with the same training system prompt, canonical query/as-of/evidence payload, native Qwen chat template, `enable_thinking=False`, greedy decoding, a requested 128-word budget, and a 512-new-token limit. The baseline disables the LoRA adapter on the same frozen base checkpoint. There is no separately trained or frozen answer-reader stage: the summaries themselves are exported as LongMemEval hypotheses, and scored for containing the required answer. This is answer-content correctness, not claim grounding or citation entailment.

The input includes every supplied oracle evidence session and both user/assistant turns, with timestamps preserved. Gold answers, `has_answer` flags, and evidence labels are outside the generator input. All 500 inputs fit: **3,115,930 native input tokens** total, maximum **23,781**, and no overflows or truncation. Chunked prefill and native KV expansion make long inputs fit the local GPU. Tests compare chunked cached generation with ordinary generation.

| Question type | Cases |
| --- | ---: |
| Single-session user | 70 |
| Single-session assistant | 56 |
| Single-session preference | 30 |
| Multi-session | 133 |
| Temporal reasoning | 133 |
| Knowledge update | 78 |

## Local grading protocol

The [official evaluator](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) is pinned at commit `9e0b455f4ef0e2ab8f2e582289761153549043fc`, with its MIT license and source hashes. Its `get_anscheck_prompt` function is used unchanged, including temporal off-by-one tolerance, knowledge-update handling, preference rubrics, and abstention rules.

**These results use a local surrogate judge, not the official GPT-4o score.** No grading API credentials were configured. The judge is the frozen original Gemma 4 E4B IT checkpoint, with all 42 text decoder layers, native final RMS normalization, tied language-head weights, and native logit softcapping. Checkpoint tensors remain bfloat16; decoder blocks stream from disk. Only the four vocabulary rows for `yes`, `Yes`, `no`, and `No` are projected. The maximum yes-variant logit is compared with the maximum no-variant logit; ties count as no. This is constrained binary classification rather than the upstream GPT-4o text-generation procedure.

Full-depth streaming and selected-row logits are checked against native Gemma on a small model with shared KV layers and padded batches. Fourteen prespecified synthetic positive/negative cases cover the six question types and abstention. At least 80% must pass before benchmark grading proceeds. This is a sanity check, not human validation of judge accuracy on LongMemEval. The judge is also the distillation teacher, so correlated errors and style preferences are possible.

Scores include overall accuracy (500-case denominator), equal-weight mean of the six question-type accuracies, per-type accuracy, and abstention accuracy. A 10,000-resample paired question bootstrap gives overall confidence intervals and the trained-minus-baseline difference. It does not account for judge errors, all correlations among questions, or variability across training seeds. Normalized exact match and token F1 are supplementary lexical diagnostics. Repetition, word-budget violations, output caps, compression, and equal-share batch latency are reported separately. A logit margin below one is flagged descriptively, without changing the decision threshold.

Recorded latency is descriptive generation-batch wall time divided equally among batch members. It excludes initial tokenization and is not an isolated speed benchmark: baseline generation briefly overlapped evaluator verification and the synthetic judge check. It should not support an inference-speed advantage claim.

## Reproduction and outputs

```powershell
.\.venv-data\Scripts\python.exe scripts/fetch_longmemeval_evaluator.py
.\.venv-train\Scripts\python.exe scripts/evaluate_longmemeval_oracle.py --stage generate
.\.venv-train\Scripts\python.exe scripts/evaluate_longmemeval_oracle.py --stage judge
```

The run directory is `runs/longmemeval-oracle-full20k/`. `selection.json` records coverage and frozen settings; `predictions/` contains per-case generated outputs and latency/cap data; the two `*.hypotheses.jsonl` files use the official `question_id`/`hypothesis` format. `judge-calibration.json`, `judge-provenance.json`, and `judgments/` contain local grading evidence. `report.json` is written only after both 500-case conditions are graded. `progress.json` records actual execution state.

For benchmark-comparable official grading, use the exported hypotheses with the pinned upstream evaluator and its specified GPT-4o judge, once an authorized grading API is configured. The locally reported percentage must retain its surrogate-judge label. Comparing KD with unchanged Qwen also combines human SFT and representation KD; a full-size matched human-SFT-only control is required to attribute a gain specifically to KD.

## Measured local results

Both conditions completed all 500 cases, with no truncated inputs or context overflows. The local judge passed all 14 synthetic checks. These are **provisional local-judge answer-content scores**, not official GPT-4o scores or grounding scores.

| Metric | Unchanged Qwen | Trained epoch 2 |
| --- | ---: | ---: |
| Overall | 77/500 (15.4%) | 98/500 (19.6%) |
| Mean of six task accuracies | 18.46% | 26.65% |
| Abstention subset | 12/30 (40.0%) | 2/30 (6.67%) |
| Single-session user | 16/70 (22.86%) | 24/70 (34.29%) |
| Single-session assistant | 30/56 (53.57%) | 35/56 (62.50%) |
| Single-session preference | 2/30 (6.67%) | 10/30 (33.33%) |
| Knowledge update | 11/78 (14.10%) | 15/78 (19.23%) |
| Temporal reasoning | 8/133 (6.02%) | 8/133 (6.02%) |
| Multi-session | 10/133 (7.52%) | 6/133 (4.51%) |

The paired overall difference is **+4.2 percentage points**, with a nominal 95% question-bootstrap interval of **+0.4 to +8.0 points**. Of 500 paired questions, 58 were judged correct only for the trained output and 37 only for the baseline. Overall intervals are 12.2–18.8% for the baseline and 16.2–23.2% for the trained output. These intervals condition on the local labels and do not cover grading mistakes. They do not establish a reliable gain under an independent judge.

| Generation diagnostic | Unchanged Qwen | Trained epoch 2 |
| --- | ---: | ---: |
| Mean output tokens | 69.03 | 118.30 |
| Mean output words | 55.11 | 95.83 |
| Output/input token ratio | 1.11% | 1.90% |
| Repeated sentences detected | 0/500 | 110/500 |
| Over 128 words | 16/500 | 99/500 |
| Hit 512-token cap | 1/500 | 13/500 |
| Empty outputs | 0 | 0 |

The repetition diagnostic detects duplicate normalized sentences of at least four words, split at periods/question marks/exclamation marks. It misses phrase loops and repeated colon-terminated lines; zero detections does not imply no repetition. Observed equal-share batch generation times averaged 2.44 seconds for baseline and 4.44 seconds for trained outputs, with the timing limitations above and an unmerged LoRA adapter. They are not an isolated latency comparison.

## Qualitative audit and interpretation

A fixed sample selected one answerable question per type and two abstentions with seed 1729: eight questions, or 16 model/judge comparisons. Assistant review agreed with 14 local labels and found two clear errors. One baseline summary explicitly contained the required Data Science certification answer but was marked incorrect with a large negative logit margin. Another baseline merely repeated that a response would follow, yet was credited with correct abstention. The audit is not independent human validation or a population error estimate. Primary scores were left unchanged; see `audit-sample.json` and `audit-review.json`.

The absolute answer-content scores are low. Under this local judge, the trained model improves some extraction/preference categories but worsens abstention and multi-session performance, while temporal reasoning stays weak. Repetition and length compliance also deteriorate. This does not support a claim of reliable grounded memory summarization, nor isolate KD's contribution from human SFT. Independent GPT-4o/human grading and a full-size matched SFT-only control remain necessary for a stronger conclusion.

There is also a context-length shift: 160/500 oracle inputs exceed 7,109 tokens, the maximum combined training/development sequence length; the oracle maximum is 23,781. This is a potential factor to investigate, not a demonstrated cause of the observed errors.

`artifacts/longmemeval-oracle-local-evaluation-v1.zip` contains all 1,000 predictions and local judgments, reference questions/answers for grading, raw metrics, bootstrap results, calibration, audit evidence, pinned official scorer/license, and reproduction code. The hypotheses and `reference_questions.jsonl` can be supplied to the upstream scorer when an authorized grading API is available. Base weights and full oracle documents remain outside this evaluation archive.
