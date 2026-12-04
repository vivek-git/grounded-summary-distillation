# Cross-tokenizer distillation for query-focused memory summaries

28 November 2026

## Summary

This experiment tested whether a frozen Gemma 4 E4B IT teacher could improve the summaries produced by Qwen3-0.6B from a question and its supplied evidence. The student retained its own tokenizer and learned from teacher hidden states aligned at shared text boundaries. The full run covered 20,000 records across six sources and used human-written summaries for supervised learning wherever available. Retrieval was outside the experiment.

On all 500 cleaned LongMemEval-oracle cases, a local Gemma judge credited the trained checkpoint with correct answer content in **98 cases (19.6%)**, compared with **77 (15.4%)** for unchanged Qwen. At the same time, correct abstention fell from **12/30 to 2/30**, multi-session accuracy fell from **10/133 to 6/133**, and duplicate sentences were detected in 110 trained outputs. The run established that cross-tokenizer representation distillation can be trained at this scale. Its generation results show a trade-off between answer coverage and behavior that matters for a grounded summarizer. [Training results](../runs/platos-kd-full20k/report.json) · [Evaluation results](../runs/longmemeval-oracle-full20k/report.json)

## Research question and dataset

The student receives a query, an optional as-of date, and supplied documents with timestamps when available. Its task is to preserve the evidence needed to answer the query, including changes over time and uncertainty. LongMemEval-oracle supplies the relevant history sessions, so the evaluation measures summarization given those sessions. It cannot measure the recall of a production retriever. [LongMemEval paper](https://arxiv.org/abs/2410.10813) · [Cleaned benchmark release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)

| Source | Train | Validation | What it supplied |
| --- | ---: | ---: | --- |
| HotpotQA | 6,438 | 200 | Supporting Wikipedia paragraphs for multi-document questions |
| SQuAD v2 | 6,438 | 200 | Context paragraphs for answerable and unanswerable questions |
| PerLTQA | 4,000 | 200 | Personal-memory queries with linked reference memories |
| RAGTruth | 1,468 | 150 | Retrieved QA passages and news articles, with annotated response candidates |
| QMSum | 987 | 150 | Specific meeting queries, selected utterances, and human-written summaries |
| LoCoMo | 669 | 100 | Conversation-memory queries with supplied evidence sessions |
| **Total** | **20,000** | **1,000** | |

All 20,000 training records supplied representation supervision. The 987 QMSum records also supplied human summary targets. RAGTruth annotations and QA labels were preserved in the corpus for research, while the full training objective used only hidden-state alignment and cross-entropy on QMSum targets. For example, the 1,287 unanswerable SQuAD training records contributed representation loss without a supervised abstention target. LongMemEval was reserved for the final evaluation. The dataset audit verified 21,286 evidence spans and found zero overlaps under the recorded split checks, which use source groups and exact fingerprints. [Dataset card](dataset-20k.md) · [Dataset audit](../data/processed/mixed20k/audit.json)

## Cross-tokenizer method

Plato’s Key used a centered rotation and a shared scale to swap hidden states between frozen language models for factual recall. This experiment adapted the mapping as a training target for a student summarizer. Gemma and Qwen each encoded the same query and evidence with their native tokenizer and chat template. A pair of hidden states was aligned only where both tokenizers ended a token at the same UTF-8 byte boundary in the shared text. The alignment also covered human summary text where available. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Alignment and distillation implementation](platos-kd.md)

The map paired Gemma decoder block 16 with Qwen block 9, using one-based block indices. For centered teacher and initial student matrices `Xc` and `Yc`, a thin singular value decomposition of `XcᵀYc` yielded a rectangular Procrustes map `R = U Vᵀ`. The mapped teacher state was `μstudent + s (hteacher − μteacher) R`, where `s = ‖Yc‖F / ‖Xc‖F`. The fit used 215,685 training anchors, resulting in a 2,560 × 1,024 map with effective rank 1,024 and scale 0.360224. The rectangular map projects teacher information into the smaller student space. [Map diagnostics](../runs/platos-kd-full20k/map.json)

Training froze the teacher, the map, and the Qwen base weights, and updated rank-8 LoRA adapters in Qwen’s attention projections. Representation loss combined cosine distance with 0.1 times relative mean squared error. The optimizer weighted this loss by 0.1 and human-summary cross-entropy by 1.0 where a reference existed. Cross-entropy applied to the human assistant turn only. The run used zero teacher-generated targets and no sequence distillation. Qwen can generate with its adapter alone. [Full training configuration](../configs/platos-kd.full.json) · [Full training notes](full-training.md)

## Pilot and full training results

The pilot matched 48 optimizer updates on 192 training records for human supervision alone and human supervision plus distillation. Both used the same data, initialization, and optimizer schedule. Human-summary validation negative log-likelihood (NLL) was **2.5907** with human supervision alone and **2.5855** with distillation, from **3.1329** initially. The difference of 0.0052, on eight human validation summaries and one seed, provides little evidence of a reliable distillation benefit. [Pilot comparison](../runs/platos-kd-comparison.json)

The full run started from the original Qwen checkpoint, trained for three epochs with an effective batch of 16 records, and completed 3,750 optimizer steps. Every training record appeared once in each epoch for 60,000 record presentations. No records were dropped or truncated. Gradient checkpointing, a cache of teacher states, and memory-efficient attention made the run feasible on a local RTX 4070 Laptop GPU with 8 GB of VRAM. Peak PyTorch tensor allocation in the final session, which included caching and training, was 5.02 GiB. [Full training notes](full-training.md)

| Validation metric | Initial | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: | ---: |
| Human-summary token NLL ↓ | 3.0127 | 2.2102 | **2.1879** | 2.2078 |
| Representation loss ↓ | 0.2389 | 0.1967 | 0.1911 | **0.1895** |

Human-summary NLL used 150 QMSum validation summaries and 11,568 target tokens. Representation loss used all 1,000 validation records. The experiment selected epoch 2 by human-summary NLL before opening the oracle test for inference. Representation alignment continued to improve in epoch 3 while human-summary NLL worsened. This divergence shows why an alignment metric alone would have selected a different checkpoint. [Per-epoch validation results](../runs/platos-kd-full20k/evaluations.json)

## LongMemEval-oracle protocol

Unchanged Qwen and the epoch-2 checkpoint received identical full oracle inputs and used greedy decoding, a requested 128-word budget, and a 512-token generation limit. All 500 inputs fit without truncation, including the longest at 23,781 Qwen tokens. Of these, 160 exceeded 7,109 tokens, the maximum sequence length observed across training and development. The contexts therefore included lengths beyond those used during training, although this comparison does not isolate the effect of length on errors. Gold answers and evidence annotations were withheld from both generators. [Evaluation configuration](../configs/longmemeval-oracle.eval.json) · [Evaluation protocol](longmemeval-oracle-evaluation.md)

The summaries were graded directly for whether they supplied the required answer content. The evaluation used the official task-specific prompts with a local, frozen Gemma 4 E4B IT judge forced to choose yes or no. Official GPT-4o grading was unavailable because no grading API was configured. The local judge was also the distillation teacher, which creates a potential source of correlated errors or preference for the trained model’s outputs. The reported percentages describe this grading setup. [Pinned upstream evaluator](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) · [Judge provenance](../runs/longmemeval-oracle-full20k/judge-provenance.json)

## LongMemEval-oracle results

| Task | Unchanged Qwen | Trained Qwen |
| --- | ---: | ---: |
| **Overall** | **77/500 (15.4%)** | **98/500 (19.6%)** |
| Equal-weight average of the six task accuracies | 18.5% | 26.6% |
| Single-session user | 16/70 (22.9%) | 24/70 (34.3%) |
| Single-session assistant | 30/56 (53.6%) | 35/56 (62.5%) |
| Single-session preference | 2/30 (6.7%) | 10/30 (33.3%) |
| Knowledge update | 11/78 (14.1%) | 15/78 (19.2%) |
| Temporal reasoning | 8/133 (6.0%) | 8/133 (6.0%) |
| Multi-session | 10/133 (7.5%) | 6/133 (4.5%) |
| Abstention subset | 12/30 (40.0%) | 2/30 (6.7%) |

The abstention cases are already included in the six task categories. On the other 470 questions, answer-content accuracy was **65/470 (13.8%)** for unchanged Qwen and **96/470 (20.4%)** for trained Qwen. The trained output alone received credit on 58 paired questions, and the baseline output alone received credit on 37. The overall gain of 4.2 percentage points had a nominal 95% paired question-bootstrap interval of **+0.4 to +8.0 points** under the local labels. The interval reflects question sampling, with grader error and training-seed variation outside its scope. [Per-case results and aggregate metrics](../artifacts/longmemeval-oracle-local-evaluation-v1.zip)

| Generation measure | Unchanged Qwen | Trained Qwen |
| --- | ---: | ---: |
| Mean output words | 55.1 | 95.8 |
| Output tokens as a share of input tokens | 1.11% | 1.90% |
| Over the requested 128 words | 16/500 | 99/500 |
| Duplicate sentences detected | 0/500 | 110/500 |
| Hit the 512-token generation limit | 1/500 | 13/500 |

The repetition check detects duplicate normalized sentences with at least four words. It can miss loops within sentences. The trained model produced longer summaries and was more likely to exceed the requested budget, so the answer-content difference was measured under identical instructions but unequal realized summary lengths. [Generation diagnostics](../runs/longmemeval-oracle-full20k/report.json)

## Interpretation and limitations

The gains were concentrated in single-session extraction, preferences, and knowledge updates. Both models struggled on temporal and multi-session questions even with the oracle evidence supplied. The drop in abstention and rise in repeated text matter for a system whose job includes recognizing insufficient evidence and compressing long histories.

The local judge passed 14 synthetic sanity checks. An assistant review of eight benchmark questions found two clear errors among 16 judgments. In one, the judge rejected a baseline summary that explicitly named the required Data Science certification. In the other, it credited a repetitive placeholder with correctly abstaining. The sample illustrates both error directions but is too small to estimate grader accuracy or adjust the benchmark score. [Sample and judgment audit](../runs/longmemeval-oracle-full20k/audit-review.json)

The full comparison combines human-summary supervision and representation distillation. It includes one training seed, one fixed layer pair, and no full-scale human-supervision-only control, so the observed difference cannot be attributed specifically to the teacher signal. The oracle metric measures answer content in the summary. Factual support for every claim, citation quality, utility to a separate reader, and official LongMemEval accuracy remain open questions. [Evaluation limitations](longmemeval-oracle-evaluation.md)

## Experiment records

The dataset archive records source revisions, split membership, and licenses. The model lock pins both original checkpoints. The training archive contains the selected epoch-2 adapter and the final epoch-3 adapter, the fitted map, and the optimizer history. The oracle archive contains all 1,000 predictions and local judgments, audit material, and hypotheses in the upstream scorer’s format. [Dataset archive](../artifacts/mixed-grounded-summary-20k-v1.zip) · [Model lock](../configs/kd-models.lock.json) · [Training archive](../artifacts/platos-kd-full20k-v1.zip) · [Oracle evaluation archive](../artifacts/longmemeval-oracle-local-evaluation-v1.zip)
