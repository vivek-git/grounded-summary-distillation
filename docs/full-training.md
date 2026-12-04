# Full 20K training run

The full run uses all **20,000 training** and **1,000 validation** records in the collected corpus. It starts from the pinned original Qwen3-0.6B checkpoint, fits the Plato's Key-inspired map on all training anchors, and trains rank-8 Qwen attention LoRA adapters for **three epochs**. It does not continue from the small pilot adapter. All 500 LongMemEval records stay outside feature calibration, optimizer updates, and checkpoint selection.

All records successfully encoded with native chat templates and tokenizers. No records were dropped or truncated. The largest teacher sequence is 7,718 tokens; the largest student sequence is 7,109 tokens. Across train and validation, the native token totals are 11,569,318 (Gemma) and 11,192,175 (Qwen). The 230,491 shared byte-boundary anchors include query/evidence text and independently human reference text where available. Outer whitespace in human summaries is trimmed to match the native templates; this normalization is recorded per encoded record.

The teacher remains the exact pinned Gemma 4 E4B IT text model. Its required decoder prefix is loaded from the original bfloat16 checkpoint and kept in VRAM when feasible, while the large embedding tables remain selective disk lookups. If memory is exhausted, extraction falls back to one-block-at-a-time streaming. CPU/CUDA tests verify identical native states for both residency strategies. Feature caches use atomic per-example files and can resume. Procrustes means, centered cross-covariance, and global scale are computed using float64 sufficient statistics, avoiding a large concatenation of all hidden states in RAM. The map uses only training records. Layer choices and loss weights remain those of the pilot: teacher block 16, student block 9, representation weight 0.1, and human CE weight 1.0.

Training uses non-reentrant activation checkpointing and recomputes human-target vocabulary projections during backward to limit memory. Human examples run through the full decoder; examples without human summaries stop at the representation layer. Microbatches group similar sequence lengths, with an effective batch of 16 records. Every training record appears exactly once per epoch. This yields **1,250 optimizer steps per epoch**, **3,750 steps total**, and **60,000 example presentations**. All 987 human QMSum summaries supply CE on each epoch. RAGTruth responses and QA answers never become imitation targets. No teacher generation or sequence KD occurs.

The local Windows run caps the PyTorch allocator at 85% of physical GPU memory and releases unused cached blocks between feature batches and optimizer steps. This leaves room for desktop/driver allocations and reduces implicit WDDM shared-memory spill. Allocation failure during a teacher batch falls back to block streaming or smaller batches rather than dropping the record.

This Windows PyTorch build has memory-efficient CUDA attention but lacks FlashAttention. Its native GQA shortcut can fall back to the quadratic math kernel. The full Qwen path therefore supplies an explicit causal/padding mask, making Transformers expand KV heads and use native memory-efficient SDPA. This preserves causal attention semantics; CPU output/gradient parity and bfloat16 CUDA checks cover the path, including checkpointing and padded batches. Initial student states cached before this change are refreshed before fitting the map; existing teacher states are preserved. Small bfloat16 differences between native kernel choices remain possible.

AdamW uses a peak learning rate of 1e-4, 3% warmup, cosine decay to 1e-5, and gradient clipping at 1.0. One seed (1729) is used. The model is evaluated on all 1,000 validation records before training and after each epoch. The best epoch is selected by human-summary token NLL on the 150 human QMSum validation references. Representation loss is also reported by source. This loss evaluation does not establish semantic grounding, citation correctness, downstream QA utility, or LongMemEval accuracy.

Optimizer/adapter checkpoints are saved atomically every 100 steps and after epoch evaluation. Restarting the same command resumes from the latest complete checkpoint. Tests compare a resumed optimizer update with uninterrupted execution, and compare checkpointed native gradients with ordinary gradients.

```powershell
.\.venv-train\Scripts\python.exe scripts/run_full_kd.py --finalize
```

Run state lives under `runs/platos-kd-full20k/`:

- `progress.json`: current stage and observed counters.
- `selection.json` and `encoded.jsonl`: full selection, hashes, token counts, and aligned inputs.
- `cache/`, `procrustes.npz`, `map.json`: frozen features and training-only mapping.
- `checkpoint.pt`: latest complete optimizer/adapter checkpoint.
- `history.jsonl`, `initial-validation.json`, `evaluations.json`: measured training/evaluation history.
- `adapter/`: best validation epoch; `last-adapter/`: final epoch.
- `report.json`: written only after all three epochs complete.

The original dataset and pilot packages remain separate. This run's actual completion state must be checked in `progress.json` and `report.json`; configuration alone is not evidence that training finished. The combined dataset includes non-commercial research terms, which also matter when using the resulting research adapter.

## Completed results

The run completed all **3,750 optimizer steps** and **60,000 record presentations**. Every epoch covered all 20,000 training records exactly once. No record was dropped or truncated. The map used **215,685 training anchors**, had cross-covariance rank 1,024, and used global scale 0.36022374. Validation/test records were excluded from fitting.

| Validation measurement | Initial | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: | ---: |
| Human-summary token NLL | 3.012738 | 2.210170 | **2.187912** | 2.207784 |
| Representation loss | 0.238902 | 0.196687 | 0.191076 | 0.189506 |

Each evaluation used all 1,000 validation records. Human-summary NLL uses all 150 QMSum validation references and 11,568 target tokens, including native end-of-turn markers. Epoch 2 is the selected checkpoint in `adapter/`; the completed epoch-3 checkpoint remains in `last-adapter/`. Epoch 3 aligned representations more closely but had worse human NLL, so alignment loss did not serve as the checkpoint-selection metric.

The teacher stayed frozen and generated no summary targets. Only Qwen LoRA adapters were optimized. The measured peak allocated GPU tensors for the final execution session, including caching and training, were **5,389,611,520 bytes (5.02 GiB)**. Driver/desktop memory is additional. Verification passed **57 tests**, including CPU/CUDA parity, checkpointed gradients, explicit-mask equivalence, streaming Procrustes statistics, epoch coverage, and optimizer resume.

The full run has one seed and fixed layers. A full-size human-SFT-only control was not run. The NLL improvement therefore cannot be attributed specifically to KD. Claim-grounding, citation, and separate downstream-reader accuracy remain unmeasured. A subsequent [local-judge oracle evaluation](longmemeval-oracle-evaluation.md) measured answer content in summaries; official GPT-4o grading is still pending. The earlier small matched control remains a separate pilot result.

The selected adapter reloaded with 224 finite LoRA tensors (2,293,760 trainable parameters), and generated on three held-out inputs without loading the teacher or providing reference targets. These spot checks exposed quality problems: the meeting summary repeated a plastic-material claim five times, the HotpotQA summary incorrectly assigned Key West's city motto to the ship, and the SQuAD response reached the 128-token cap. These are documented in `qualitative-review.json` beside the raw generations. Lower token NLL did not establish reliable grounded generation. The model remains an experimental research checkpoint requiring better generation/grounding evaluation and a matched full-size control.

`artifacts/platos-kd-full20k-v1.zip` contains best/final student adapters, the frozen map, measured reports, epoch coverage and complete optimizer history, configuration, tests, and reproduction code. Its packager verifies the 3,750-step history, all epoch coverage records, CRCs, and per-file hashes. Base-model weights, feature caches, corpus files, and optimizer checkpoint tensors stay outside the archive. The separate dataset package supplies the corpus; checkpoint pins identify the exact base models.
