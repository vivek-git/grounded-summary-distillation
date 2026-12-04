# Gemma-to-mT5 Procrustes layer experiment

Across 500 LongMemEval-oracle cases per configuration, mT5 encoder blocks 2 and 4 each scored 0.0% and block 6 scored 0.2%. Released mT5-small scored 0.8%. Every trained configuration substantially reduced development NLL and every oracle output retained a span-corruption marker. [Machine-readable evaluation](../runs/platos-kd-mt5-layers/report.json)

## Setup

The three runs start from `google/mt5-small` and align one encoder block per run. The student blocks are 2, 4, and 6, numbered from 1. The frozen bfloat16 Gemma 4 E4B IT decoder block 16 supplies the teacher states for every condition. Plato’s Key uses a centered rotation and one global scale to transfer factual representations between frozen models. This experiment uses that map as a fixed training target for an encoder-decoder summarizer. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

Each tokenizer processes the same query and evidence with its native formatting. A cached Gemma input anchor is paired with an mT5 encoder state only when both tokenizers end a token at the same UTF-8 byte boundary. The teacher state encodes the preceding context. The matching mT5 encoder state can also attend to later input tokens. Each 2,560 × 512 map is fit separately to the initial encoder on the same 50,040 training anchors and frozen before fine-tuning. [Training runner](../scripts/run_mt5_layer_alignment.py)

| mT5 encoder block | Effective map rank | Global scale |
| --- | ---: | ---: |
| 2 | 512 | 6.9231 |
| 4 | 512 | 12.0389 |
| 6 | 512 | 18.5711 |

The fitted matrices have orthonormal columns to within `6.3e-9` maximum elementwise error. [Block 2 fit](../runs/platos-kd-mt5-layers/layer-2/map.json) · [Block 4 fit](../runs/platos-kd-mt5-layers/layer-4/map.json) · [Block 6 fit](../runs/platos-kd-mt5-layers/layer-6/map.json)

The pilot uses 2,987 common training records and 1,000 development records. The training split includes 987 human-written QMSum summaries and 400 records each from HotpotQA, LoCoMo, PerLTQA, RAGTruth, and SQuAD v2. Every training record provides input-side representation supervision. Decoder cross-entropy uses only the human-written QMSum targets. No LongMemEval cases, teacher-generated summaries, or sequence distillation are used in training. [Selection manifest](../runs/platos-kd-mt5-layers/selection.json)

Each run trains rank-8 attention LoRA adapters for three epochs using the same example order, effective batch size of 16, and learning-rate schedule. The loss weights are 1.0 for the human-summary cross-entropy and 0.1 for representation matching. The checkpoint with the lowest token-weighted human-summary development NLL is selected independently for each layer. The oracle test is held out from training and checkpoint selection. [Layer configuration](../configs/platos-kd.mt5-layers.json)

## Development results

The starting human-summary NLL was 17.253 for all three runs. Each run completed 561 optimizer updates and selected its epoch-3 adapter on 14,454 tokens from 150 human-written development summaries. Representation loss was measured over all 1,000 development records.

| mT5 encoder block | Epoch 1 NLL | Epoch 2 NLL | Epoch 3 NLL | Initial representation loss | Epoch 3 representation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.458 | 3.238 | 3.209 | 0.3574 | 0.3483 |
| 4 | 3.379 | 3.224 | 3.205 | 0.2970 | 0.2962 |
| 6 | 3.388 | 3.226 | 3.209 | 0.2099 | 0.2112 |

The per-epoch results record the selected adapter hashes. [Block 2 training](../runs/platos-kd-mt5-layers/layer-2/training-report.json) · [Block 4 training](../runs/platos-kd-mt5-layers/layer-4/training-report.json) · [Block 6 training](../runs/platos-kd-mt5-layers/layer-6/training-report.json)

## Evaluation

Each selected adapter is evaluated on the same 500 LongMemEval-oracle cases as the released mT5-small checkpoint. Greedy decoding uses the same 512-token limit and requests a 128-word query-focused summary from the supplied oracle evidence. The local full-depth Gemma 4 E4B IT judge uses the pinned task-specific LongMemEval prompts to score answer content. A supervised-only mT5 run with the same schedule would be needed to estimate the contribution of representation matching beyond human-summary fine-tuning. [Released-model baselines](longmemeval-baselines.md)

The human-supervised training inputs have a median length of 1,400 mT5 tokens and a maximum of 7,159. The oracle inputs have a median of 7,608.5 tokens and a maximum of 30,313. There are 279 oracle inputs longer than the longest human-supervised example. The benchmark retains the full oracle evidence.

## Oracle results

| mT5-small configuration | Overall | Task average | Abstention | Outputs with span markers | Median words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released checkpoint | 4/500 (0.8%) | 0.50% | 0/30 | 500/500 | 4 |
| Encoder block 2 alignment | 0/500 (0.0%) | 0.00% | 0/30 | 500/500 | 7 |
| Encoder block 4 alignment | 0/500 (0.0%) | 0.00% | 0/30 | 500/500 | 7 |
| Encoder block 6 alignment | 1/500 (0.2%) | 0.30% | 0/30 | 500/500 | 8 |

The only credited adapted output was a block 6 span completion that contained the correct name in a single-session assistant question. The four credited released-model outputs were numeric fragments. Block 4 had the lowest development NLL. Block 2 had the largest decline in development representation loss. These development improvements coincided with near-zero oracle answer accuracy.

For each adapter, the 500 prediction IDs, prompt hashes, and input lengths matched those of released mT5-small. There were zero truncated inputs and zero empty outputs. The local judge passed all 14 calibration checks. The recorded scores use the local answer-content judge, and the benchmark’s original GPT-4o scores are unavailable for this experiment. [Block 2 outputs](../runs/platos-kd-mt5-layers/mt5_layer_2.hypotheses.jsonl) · [Block 4 outputs](../runs/platos-kd-mt5-layers/mt5_layer_4.hypotheses.jsonl) · [Block 6 outputs](../runs/platos-kd-mt5-layers/mt5_layer_6.hypotheses.jsonl) · [Judge calibration](../runs/platos-kd-mt5-layers/judge-calibration.json)
