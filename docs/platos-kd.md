# Plato's Key-inspired Gemma-to-Qwen distillation

This experiment extends the representation mapping idea in [Plato's Key, Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) to **Gemma 4 E4B IT → Qwen3-0.6B**. The original work swaps hidden representations between frozen base models for factual recall. It does not demonstrate grounded summarization distillation or this teacher/student pair. The KD loss and training procedure here are an experimental extension.

## Implemented path

1. Read the collected training and validation partitions. Keep all LongMemEval cases outside calibration, optimization, and checkpoint selection.
2. Render the same canonical evidence payload with each model's native chat template, with thinking disabled. Native tokenizer IDs, vocabulary sizes, and sequence lengths can differ.
3. Select anchors within the query and evidence text, plus human summary text where available. Convert the token offsets into shared UTF-8 byte coordinates and keep only common token-end boundaries. Role markers, JSON metadata fields, padding, and tokens crossing a segment boundary are excluded. No sequence is silently truncated.
4. Extract the output residual at Gemma decoder block **16** and Qwen block **9**, using one-based block indices. These are prespecified pilot layers, not a task-validated best layer pair.
5. Fit a rectangular Procrustes map on training anchors only. For row-major X (teacher) and Y (initial student), center each matrix; compute U,S,Vt = SVD(Xc.T @ Yc), R = U @ Vt, and s = ||Yc||F / ||Xc||F. The frozen target is mu_student + s * (h_teacher - mu_teacher) @ R. For these models R is **2560 × 1024** and necessarily discards some teacher information.
6. Update Qwen LoRA adapters using the mapped teacher states. Keep the teacher and map frozen. Add human-summary cross-entropy only for independently human-authored QMSum references; mask all prompt tokens. QA answers and RAGTruth candidate responses are not imitation targets.

The representation loss is cosine distance plus 0.1 times a relative mean-squared error. The MSE term preserves a learning signal for the mapped scale. The pilot's total objective weights representation loss by 0.1 and human-summary CE by 1.0. No teacher completion is sampled, and no vocabulary-index KL is computed.

## Local memory strategy

The local machine has an RTX 4070 Laptop GPU with 8 GB VRAM and 16 GB system RAM, with little free system memory at preflight. The teacher checkpoint is about 16 GB in bfloat16. Loading teacher and student conventionally would exceed these practical limits.

`StreamingGemmaTeacher` memory-maps the original safetensors, reads only the requested rows of the main and per-layer embedding tables, and materializes one decoder block at a time. It keeps the native Transformers embedding scales, PLE projections, rotary embeddings, attention masks, and decoder operations. It captures the requested block output and stops before later blocks or the vocabulary head. Earlier hidden states are unaffected by those later blocks. This uses the exact checkpoint tensors; no quantization or smaller replacement teacher is introduced.

Small-model tests compare this loader with native Gemma on CPU and bfloat16 CUDA, including padded batches. These parity tests passed. Qwen tests also verify nonzero adapter gradients for prefix KD and human-summary CE, and detached teacher targets. This establishes implementation checks, not transfer effectiveness.

## Pilot scope

The completed configuration selected **32 training and 8 validation records per source**, subject to both native tokenizations fitting **1,536 tokens**. This gave 192/48 examples across the six sources, with up to 24 anchors per input or human-summary segment. Selection shortfalls fail explicitly. This is a short-context cohort of the 20K corpus, not a completed 20K training run. The frozen map was fit on 3,109 training anchors, with cross-covariance rank 1,024 and global scale 0.35679.

Training uses rank-8 LoRA adapters, 48 optimizer steps, gradient accumulation of four, and learning rate 1e-4. The map is fit against the unchanged student's representations, then remains fixed while the student learns. Cache identity includes checkpoint revisions, encoded prompts, selected layers, Torch/Transformers versions, and loader source hash. Partial cache files are replaced only after complete writes.

Evaluation reports fixed held-out representation losses and human-summary token NLL before and after adapter updates. It does not establish claim grounding, citation correctness, downstream QA utility, or LongMemEval accuracy. Shuffled-map, random-map, functional layer-selection, and multiple-seed controls remain necessary before a quality claim. The original Plato's Key finding that geometric similarity need not predict functional transfer is especially relevant.

The human summary stage uses plain summary text because QMSum has no claim-to-citation JSON labels. Production citation-format training remains separate work. QA reward adaptation is not part of this pilot.

## Measured pilot results

| Fixed validation measure | Initial Qwen | Human SFT only | Human SFT + KD |
| --- | ---: | ---: | ---: |
| Human-summary token NLL (lower is better) | 3.13290 | 2.59065 | 2.58548 |
| Representation loss (lower is better) | 0.278770 | 0.281735 | 0.275688 |

Both runs used identical selected records, native tokenizations, initial model, LoRA initialization seed (1729), fixed map, 48-step schedule, optimizer, and human-target CE. The control changed only representation weight from 0.1 to zero and reused the verified feature caches. Non-human records have zero objective in the control; zero-gradient steps retain the same AdamW schedule. Each run saw 32 human QMSum training references. Validation NLL uses eight QMSum references with **547 target tokens**, including native end-of-turn markers. Representation loss averages all 48 validation records, not just QMSum.

KD's NLL is 0.00517 lower (about 0.20%) than the matched control. Most improvement over the initial model also occurs with human SFT alone. This single-seed, small-sample difference is not evidence of a reliable KD advantage. Alignment improved modestly, which checks that the objective can move the student toward the mapped teacher states. It does not show better grounded summaries. No teacher generation, sequence KD, or LongMemEval training/selection occurred.

The KD adapter has 224 updated LoRA tensors and about 9.2 MB of weights. Its base checkpoint is pinned in `adapter_config.json`; the teacher and map are not needed for student inference. Peak allocated GPU tensors were 8,431,834,624 bytes (7.85 GiB), close to the local GPU limit. These allocation figures exclude some driver/desktop overhead and do not prove absence of shared-memory spill.

## Run and outputs

```powershell
python -m venv --system-site-packages .venv-train
.\.venv-train\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-train\Scripts\python.exe -m pip install -r requirements-kd.txt
.\.venv-data\Scripts\python.exe scripts/fetch_kd_models.py
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
.\.venv-train\Scripts\python.exe -m unittest discover -s tests -p test_kd_runtime.py -v
.\.venv-train\Scripts\python.exe scripts/run_platos_kd.py
.\.venv-train\Scripts\python.exe scripts/run_platos_kd.py --config configs/platos-kd.human-sft-control.json
.\.venv-train\Scripts\python.exe scripts/compare_kd_pilots.py
.\.venv-train\Scripts\python.exe scripts/inspect_kd_adapter.py
.\.venv-train\Scripts\python.exe scripts/package_kd_pilot.py
```

Windows Application Control blocked the newest tokenizer wheel; the supported `tokenizers==0.23.1` release passed the native tests. Native CUDA execution needed the approved execution path outside the sandbox. No Windows security setting was changed.

`configs/kd-models.lock.json` records immutable checkpoint revisions and download hashes. Model files stay under `.cache-kd/models/`. The downloader uses checked HTTP byte ranges for large files and verifies their upstream SHA-256. `configs/platos-kd.pilot.json` defines the experiment.

The runner writes `runs/platos-kd-pilot/selection.json`, `encoded.json`, per-example representation caches, `procrustes.npz`, `map.json`, `history.json`, the student-only `adapter/`, and `report.json`. The report is the authority on whether a run completed and what it measured. An adapter does not require the teacher at inference.

`runs/platos-kd-comparison.json` checks that the runs match and records their differences. `runs/platos-kd-pilot/adapter-inspection.json` verifies reload and saves held-out student generations as qualitative examples, without summary-quality scoring. `artifacts/platos-kd-pilot-v1.zip` packages adapters, map, reports, configuration, and reproduction code. It excludes base-model weights, raw feature caches, and corpus files; use the separate dataset package for the corpus. The mixture includes non-commercial research data; model use must also respect the base checkpoint terms. LoCoMo and PerLTQA examples contributed representation supervision, so treat the resulting adapter as a research artifact under the relevant data terms.
