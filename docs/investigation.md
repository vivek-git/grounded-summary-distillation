# Investigation protocol

## Objective and boundaries

Given query q, optional as-of time t, and supplied documents D, learn a student summary S(q,D,t) containing the evidence needed by a downstream reader. Each factual summary claim should cite one or more supplied spans. The dual encoder is fixed and external. Oracle evidence tests the summarizer independently of retrieval; a later frozen-retrieval evaluation measures deployment sensitivity separately.

Distinguish an answer, which can be a short value, from a summary, which preserves the supporting facts and temporal context needed to derive an answer. Input evidence sessions can still contain irrelevant turns, contradictions, and outdated facts. “Ground truth documents” does not mean every statement in every session is currently true.

## Verified research and proposed extension

[Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) maps centered hidden representations across frozen language models with a rotation and global scale. Its intervention uses a residual hidden state at a subject boundary, not an attention KV-cache key. Its reported setting is factual recall in base models; post-trained summarizers and a 0.6B recipient require new evidence. This project extends the mapping into a student training loss rather than reproducing the original frozen-state swap experiment.

**Our hypothesis:** supervision in the teacher's evidence-conditioned representation space improves student factual coverage per output word without increasing unsupported claims. A Procrustes map is a constrained baseline; it may discard useful teacher dimensions or fail under instruction tuning. This hypothesis can fail even when representation similarity improves.

## Training signals without sequence KD

The primary loss is L = L_human + lambda_rep L_rep. L_human is ordinary next-token cross-entropy on independently human-authored summaries; mask the prompt and padding. No teacher completion is a target. Existing RAGTruth responses remain candidates for grounding supervision, not summary-imitation data. Human CE and teacher-forced forward passes on human text are not sequence KD.

For shared text anchors a and selected layers, use L_rep = mean_a[1 - cos(h_student[a], stopgrad(map(h_teacher[a])))] with zero vectors masked. Include query/evidence anchors and, where human summaries exist, aligned human-summary anchors. Input-only alignment is an ablation, since it does not directly teach a summary decoder. Compare loss weights 0.03/0.1/0.3 on validation, with the same training tokens and initialization as human SFT.

For a learned projection, detach teacher activations but train the projection and student; stop-gradient must not block projection learning. For frozen Procrustes, detach both map and teacher. Keep map-fit data separate from validation/test; anchor-count and covariance rank matter more than a nominal document count. Monitor representation collapse and human-summary loss.

QMSum human summaries supply content supervision, but do not have citation spans. First measure uncited summary content; add a small human-annotated claim/citation training and validation set for the final output contract. Do not present automatically copied spans or teacher-invented citations as gold. Avoid silently forcing unsupported summary content when restricting QMSum to annotated relevant utterances: audit coverage, retain all annotated ranges, and compare full-transcript vs oracle-span conditions.

An optional reference-free adaptation phase samples summaries from the **student**, scores factual support, relevance, citations, and abstention using a frozen teacher plus independent checks, and optimizes a policy-gradient objective. This is planned, not implemented. Reward calibration and nonempty-summary incentives are necessary to prevent refusal-only or very short outputs from exploiting precision rewards. RAGTruth annotations can calibrate a grounding judge; teacher-only self-evaluation is insufficient.

## Cross-tokenizer alignment

1. Freeze a canonical query/evidence rendering. Each model uses its native chat template and tokenizer. Never align token indices or vocabulary IDs directly.
2. Obtain fast-tokenizer character offsets on each rendered prompt, verify that the canonical content is preserved exactly once, and map offsets back to canonical UTF-8 byte coordinates. Exclude role markers, padding, and special tokens.
3. Choose common token end boundaries for evidence sentences, document ends, the query, and human-summary sentences. If an intended boundary is absent, retreat to a common boundary within a fixed limit or drop it and record coverage. Never include a token extending beyond the chosen anchor: a causal hidden state would see future text.
4. Compare last-token residual states at these common ends. A boundary can still fall inside a word after retreat; report distance and test exact sentence ends through separate prefix tokenization if coverage is poor. Replaying an exact prefix is more expensive but avoids arbitrary token pooling.
5. Validate template offsets and hidden-state layer conventions with real models. Index 0 in a Transformers hidden-state tuple is generally an embedding output; hook decoder-block outputs consistently and record layer numbers as one-based block indices.

The CPU helper accepts offsets already expressed against canonical text. Model-template offset translation and GPU activation collection remain integration work. Overlap-weighted pooling across arbitrary token spans is not the default because it can introduce future-context differences.

## Rectangular Procrustes

Use row-major matrices X (N x d_teacher) and Y (N x d_student), paired on identical text anchors from training only. Center them; compute U, singular_values, Vt = svd(X_centered.T @ Y_centered, full_matrices=False); R = U @ Vt. Map X to mu_student + scale * (X - mu_teacher) @ R. The default scale is norm(Y_centered)/norm(X_centered); compare the fitted least-squares scalar separately.

For the requested teacher-to-student direction the published widths imply a 2560 x 1024 map. This is a dimension-reducing semi-orthogonal projection: it cannot preserve all teacher information. Frobenius-ratio scaling does not necessarily match the projected output norm. Log fit rank and held-out error. A learned linear map and a low-rank map are essential controls. A diagnostic injection experiment may replace a small number of student states with mapped teacher states; it requires teacher computation at inference and is not the deployable student result.

## Dataset and leakage policy

- Keep all LongMemEval cases held out from fine-tuning, map fitting, prompt selection, and reward calibration. Treat human annotation of a final evaluation subset as evaluation-only. Preserve answers, has_answer labels, evidence-session IDs, and abstention annotations outside model prompts.
- Use QMSum official meeting splits; all queries from a meeting stay together. The adapter uses specific queries and their inclusive relevant utterance intervals. General queries can be added as a separately labeled full-meeting condition.
- Preserve RAGTruth official train/test membership, grouped by source_id across every model response. Derive a validation partition from training source groups before calibration. Human labels identify unsupported spans in candidates, not ground-truth summary text. “implicit_true” is still outside supplied evidence under strict grounding.
- Hash normalized document text to detect exact reuse across splits. Connected overlaps must remain in one partition. The included audit rejects conflicts for groups and documents/bundles of at least 80 normalized characters; short boilerplate is excluded from content matching. It does not detect semantic paraphrases or hidden benchmark pretraining contamination. Manually review near duplicates and source lineage before a publishable run.
- Record upstream revisions, file SHA-256, subset IDs, prompt hash, and split manifest. Dataset download and licensing review occur before redistribution. Do not replace oracle evidence with retriever results under the same experiment label.

## Experiments and decisions

| Comparison | Question |
| --- | --- |
| Teacher vs unchanged student on identical evidence | Is the teacher a useful quality ceiling for this task? |
| Human SFT vs projection KD vs Procrustes KD | Does teacher information improve beyond task training? |
| Random and shuffled-pair maps | Is transfer more than an extra loss or regularization? |
| Input-only vs input-plus-human-summary anchors | Does the output-side signal matter? |
| Layer pairs chosen by validation task quality vs representation cosine | Does geometric similarity predict functional transfer? |
| On-policy extended ULD | Is a cross-tokenizer output-distribution method stronger? |
| Reordered evidence, obsolete facts, missing evidence, distractors | Does grounding survive realistic perturbations? |

The optional [GOLD trainer](https://huggingface.co/docs/trl/main/gold_trainer) extends [ULD](https://arxiv.org/abs/2402.12030) to text-aligned cross-tokenizer logits. It remains a separate planned baseline. Inspect the pinned trainer implementation: allow student rollouts only, disable teacher sequence generation and target CE, verify Gemma tokenizer support, output wrappers, and multimodal text-only model loading. A generic same-vocabulary GKD loop is not interchangeable with this setup. The original rank-based ULD also does not establish semantic equivalence of vocabulary entries.

## Evaluation

Evaluate a summary as individual claims linked to exact document spans. Primary measures: claim support precision, query-relevant gold fact recall, citation entailment precision and coverage, temporal/current-value accuracy, contradiction rate, and abstention precision/recall/F1. Missing gold facts and incorrect refusals must be counted; a citation's existence or a quote match does not establish that a claim follows from it. ROUGE/BERTScore, when references exist, are secondary.

For LongMemEval, freeze a downstream answer reader and compare question-only, full-oracle-evidence, and summary-only conditions. Export the reader's answer for official QA evaluation; do not call answer agreement a summary faithfulness metric. Also measure the student's supported content directly, with an independently judged and human-audited subset. Stratify by question type, evidence length, multiple sessions, updates, and abstention. Report RAGTruth grounding results separately from oracle memory results.

At 64/128/256-word summary budgets, compare query-fact recall at matched claim-support precision and plot the quality/compression frontier. Count tokens with the deployed student tokenizer, separately report words/bytes, and keep the same evidence content for both models. Pilot at 8192 student input tokens, reject and report overflow, then evaluate a larger-budget cohort. Never silently clip evidence to claim full-oracle evaluation.

Use three seeds, paired group bootstrap intervals, source/meeting grouping for uncertainty, fixed decoding, and identical budgets. Count the teacher's training/cache cost separately from student-only inference. Teacher size labels describe effective parameters; measure total resident weight memory, KV cache, activations, and adapter memory on the actual hardware rather than estimating VRAM from “4B.”

## Execution stages

1. Validate adapters on downloaded upstream files; freeze splits, revisions, and hashes. Hand-audit 30-50 representative cases and define summary/citation labels.
2. Integrate model loading and tokenizer/template offset mapping. Run unchanged student and teacher baselines on a development corpus distinct from LongMemEval. Establish a real teacher quality gap.
3. Train human SFT, then collect paired train activations and fit projection variants. Select layers and weights on validation task quality. Keep a disjoint calibration group to test transfer.
4. Compare matched-budget distillation runs and controls. Only proceed to full evaluation if grounding does not deteriorate while coverage improves.
5. Add optional on-policy ULD or scalar-reward adaptation. Finalize dependency locks and run manifests, then evaluate held-out data once choices are frozen.

Stop or revise if the teacher hallucinates more than the student, Procrustes gains disappear against shuffled/random controls, the map fails on held-out anchors, or apparent improvements come entirely from longer summaries. A [small real-checkpoint KD pilot and human-only control](platos-kd.md) have now completed. They establish executable representation transfer and report token NLL, but do not establish functional summary-quality gains or a LongMemEval score.
