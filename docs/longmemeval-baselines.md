# Released model baselines on LongMemEval-oracle

The comparison uses the 500 cleaned LongMemEval-oracle cases from the distillation experiment. The question, date, and supplied evidence sessions are the same across models. The models generate query-focused summaries under a requested 128-word budget and a 512-new-token limit with greedy decoding. Gemma and Qwen use their native chat formatting with thinking disabled. mT5-small receives the same instruction and evidence in a text-to-text `summarize:` prompt. [Oracle evaluation protocol](longmemeval-oracle-evaluation.md)

All scores below use the local bfloat16 Gemma 4 E4B IT judge and the pinned LongMemEval task prompts. The judge grades whether the summary contains the required answer or correctly identifies an unanswerable question. Official GPT-4o scores are unavailable for this run. Using E4B for both generation and grading may favor its own output style or reproduce its errors. [Pinned scorer](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py)

| Released checkpoint | Inference precision | Overall | Task average | Abstention |
| --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | BF16 | 77/500 (15.4%) | 18.46% | 12/30 (40.0%) |
| Gemma 4 E2B IT | Original BF16 weights | 158/500 (31.6%) | 38.47% | 17/30 (56.7%) |
| Gemma 4 E4B IT | FP8 decoder linear weights, BF16 computation and output head | 202/500 (40.4%) | 46.30% | 25/30 (83.3%) |
| mT5-small | BF16 with native FP32-sensitive modules | 4/500 (0.8%) | 0.50% | 0/30 (0.0%) |

| Question type | Qwen3-0.6B | Gemma 4 E2B IT | Gemma 4 E4B IT | mT5-small |
| --- | ---: | ---: | ---: | ---: |
| Knowledge update | 11/78 | 31/78 | 48/78 | 0/78 |
| Multi-session | 10/133 | 14/133 | 21/133 | 3/133 |
| Single-session assistant | 30/56 | 55/56 | 55/56 | 0/56 |
| Single-session preference | 2/30 | 4/30 | 3/30 | 0/30 |
| Single-session user | 16/70 | 42/70 | 53/70 | 0/70 |
| Temporal reasoning | 8/133 | 12/133 | 22/133 | 1/133 |

Gemma 4 E4B IT led overall and on abstention. Both Gemma models answered 55 of 56 single-session assistant cases. Even the strongest overall baseline answered at most 22 of 133 cases in either multi-session or temporal reasoning.

The existing Qwen baseline was reused after verifying the oracle data hash against its run manifest. E2B uses the published weights through the native Gemma text model. E4B uses the original published checkpoint with its decoder linear weights packed to FP8 to fit the local GPU. Both Gemma models read the per-layer embedding table from disk. mT5 processes full bidirectional encoder attention in query chunks, including the model’s learned relative-position bias. [Qwen model card](https://huggingface.co/Qwen/Qwen3-0.6B) · [E2B model card](https://huggingface.co/google/gemma-4-E2B-it) · [E4B model card](https://huggingface.co/google/gemma-4-E4B-it) · [mT5-small model card](https://huggingface.co/google/mt5-small)

The E2B run initially stopped at the first token for 14 cases across five batches. At the original input widths the first-token stops reproduced. Adding masked padding up to the next multiple of 32 recovered all 14 summaries without changing the prompts or evidence. Five of the recovered outputs passed the judge. The corrected predictions are used in the table. E4B had no empty outputs, and all four runs retained the full evidence. The local judge passed 14 of 14 calibration checks. [Padding audit](../runs/longmemeval-oracle-baselines/gemma-padding-audit/report.json) · [Judge calibration](../runs/longmemeval-oracle-baselines/judge-calibration.json)

The released mT5-small checkpoint is pretrained for span corruption. All 500 outputs contained a span marker, and the four positive judge labels came from fragments ending in a number that matched an acceptable numeric answer. Those fragments did not provide coherent summaries. The table retains the judge-assigned scores, which measure answer content under this rubric. [mT5-small outputs](../runs/longmemeval-oracle-baselines/mt5_small.hypotheses.jsonl) · [Machine-readable metrics](../runs/longmemeval-oracle-baselines/report.json)
