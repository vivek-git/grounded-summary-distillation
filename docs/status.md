# Implementation status

## Implemented

- Native LongMemEval-oracle, RAGTruth QA/Summary, and QMSum specific-query adapters.
- Canonical records, prompt/label separation, human-only generator-target guard, and split leakage audit.
- UTF-8 boundary conversion and shared token-end alignment for unequal tokenizations.
- NumPy rectangular Procrustes mapping, rank diagnostics, and cosine representation loss.
- Optional PyTorch cosine loss with frozen-teacher and trainable-projection gradient semantics.
- Strict experiment-policy checks, citation/quote structural validation, CLI normalization and a synthetic demo.
- Unit tests exercise unequal token boundaries, Unicode, leakage, annotation isolation, provenance rejection, and map recovery. See artifacts/validation.txt after local verification.
- [Collected 20K mixed-source corpus](dataset-20k.md), plus 1K validation and all 500 LongMemEval-oracle evaluation cases, with pinned downloads, source licenses, exact record selection, checksums, and offline auditing.
- Immutable Gemma 4 E4B IT / Qwen3-0.6B checkpoint pins and verified local downloads.
- Native chat-template offset translation; content-only UTF-8 anchors; exact streamed Gemma text-prefix loading with CPU/CUDA native parity checks.
- Activation caches, training-only frozen Procrustes fitting, Qwen LoRA optimizer updates, human-target-only CE, validation losses, and adapter serialization.
- [Completed KD pilot and matched human-only control](platos-kd.md): 192 training / 48 validation records, 48 optimizer steps each. This is a short-context pilot, not full-corpus training.
- [Completed full 20K training](full-training.md): 20,000 records across three epochs, 3,750 optimizer steps, 60,000 record presentations, and no drops/truncation. Initial and per-epoch validation cover all 1,000 records. Best human-summary token NLL is 2.1879 at epoch 2, from 3.0127 initially. Epoch 3 is retained separately. Optimizer resume, bounded-memory calibration, native CPU/CUDA parity, and memory-efficient attention checks passed; see the measured report and adapter inspection.
- [Completed 500-case oracle evaluation](longmemeval-oracle-evaluation.md): 1,000 generated outputs and local Gemma judgments for unchanged/trained Qwen. All oracle inputs fit without truncation. Provisional overall answer-content scores are 15.4%/19.6%; task averages 18.46%/26.65%. The local grader has documented errors and is not the official GPT-4o score. Current verification passed 61 tests.

## Planned, not implemented

Gold citation annotation; independent semantic grounding and relevant-fact labels; frozen answer-reader evaluation; QA reward training; GOLD integration and compatibility checks; shuffled-map and layer-pair ablations; multiple-seed functional benchmarks.

`requirements-kd.txt` records the tested direct runtime versions. The Gemma runner uses its native text model with selective checkpoint loading, preserving PLE and decoder operations. The pilot's peak allocated GPU tensors were about 7.85 GiB; the complete training run used bounded allocation and memory-efficient attention and peaked at 5.02 GiB in its final session. Driver/desktop memory is additional.

The dataset, pinned model weights, pilot/control adapters, full-run best/final adapters, and measured reports exist locally. No teacher-generated summary corpus was created. LongMemEval was excluded from calibration, optimization, and checkpoint selection. Local surrogate answer-content scores have now been measured; independent official GPT-4o grading remains pending.

The full adapter reload and three generation checks passed as execution checks. Manual review found repetition, an unsupported attribution, and a generation reaching its token cap. These observed quality issues are saved with the raw outputs; execution success and lower NLL do not establish grounded-summary quality.
