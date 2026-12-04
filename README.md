# Grounded summary distillation

Investigation project for a **query-focused, grounded summarizer** that consumes an already selected evidence set. The existing dual-encoder retriever is outside this project. The student must produce a short synthesis, preserve dates and corrections, cite evidence, and abstain when the supplied material is insufficient.

Teacher: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it). Student: [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B). Their native tokenizers remain separate. Immutable revisions and checkpoint hashes are recorded in `configs/kd-models.lock.json`.

**No sequence KD.** Never generate teacher summaries and train the student to reproduce them. Human-reference supervised learning is allowed; teacher signals are hidden representations, soft labels, or scalar rewards. Native tokenizers remain in use, so “tokenizer-independent transfer” is more precise than “tokenizer-free models.”

## Results

All scores use the same 500 LongMemEval-oracle cases and a local Gemma 4 E4B IT answer-content judge. The Gemma 4 E4B IT generation baseline uses FP8 decoder weights.

| Condition | Correct answers | Correct abstentions |
| --- | ---: | ---: |
| Gemma 4 E4B IT released | 202/500 (40.4%) | 25/30 |
| Gemma 4 E2B IT released | 158/500 (31.6%) | 17/30 |
| Qwen3-0.6B released | 77/500 (15.4%) | 12/30 |
| Qwen3-0.6B Procrustes, 20K records | 98/500 (19.6%) | 2/30 |
| mT5-small released | 4/500 (0.8%) | 0/30 |
| mT5-small Procrustes, encoder block 2 | 0/500 (0.0%) | 0/30 |
| mT5-small Procrustes, encoder block 4 | 0/500 (0.0%) | 0/30 |
| mT5-small Procrustes, encoder block 6 | 1/500 (0.2%) | 0/30 |

The two 192-record Qwen pilots used development evaluation. [Matched pilot and control](docs/platos-kd.md) · [Full Qwen experiment](docs/experiment-report.md) · [Released baselines](docs/longmemeval-baselines.md) · [mT5 layer experiment](docs/mt5-layer-alignment.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/grounded_summary/` | Record adapters, prompts, hidden-state alignment, training, and evaluation |
| `configs/` | Run configurations and pinned model, dataset, and scorer revisions |
| `scripts/` | Dataset preparation, training, evaluation, and MLflow import entry points |
| `tests/` | Data, alignment, model runtime, and evaluation tests |
| `docs/` | Dataset card, experiment reports, and reproduction instructions |

Paths under `data/raw/`, `data/processed/`, `.cache-kd/`, `runs/`, and `artifacts/` refer to local outputs. These include the dataset copies, checkpoint weights, per-example predictions, and MLflow SQLite database. The GitHub repository contains source code, configuration, and aggregate results. `scripts/import_mlflow_experiments.py` imports the ten conditions from completed local run reports.

## Dataset decision

| Dataset | Role | Limitation |
| --- | --- | --- |
| [LongMemEval-oracle](https://github.com/xiaowu0162/LongMemEval) | Primary held-out memory/temporal evaluation with evidence sessions already supplied | 500 evaluation cases, reference answers rather than reference summaries; preserve the benchmark for evaluation |
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | Grounding supervision and hallucination stress tests; QA and Summary subsets | Responses are model-generated and human-annotated, not gold summaries; Summary is generic news summarization, QA uses retrieved passages rather than oracle evidence |
| [QMSum](https://github.com/Yale-LILY/QMSum) | Candidate human-summary training/development corpus; supplied relevant utterance ranges emulate oracle evidence | Meeting-domain transfer must be measured; its existing summaries do not contain our citation format |

RAGTruth complements the oracle task with grounding annotations. Its existing responses are used for grounding research only.

## Research direction

The implemented experiment pairs human-summary training with text-aligned representation KD. Independently tokenize the same content; compare hidden states at shared text boundaries and map the teacher's states into student dimensions. A frozen Procrustes rotation/scale is inspired by [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). That work studies frozen-model factual representation transfer. Applying it as a summarization training loss is an experimental extension; functional summary-quality gains remain unestablished.

An optional cross-tokenizer logit baseline uses student rollouts and [GOLD/extended ULD](https://huggingface.co/docs/trl/main/gold_trainer). It must have zero teacher-generation probability and zero teacher-target cross-entropy. Raw vocabulary-index KL is invalid here.

See [the investigation plan](docs/investigation.md), [data contract](docs/data-contract.md), [verified sources](docs/sources.md), and [implementation status](docs/status.md).

The [Plato's Key KD experiment](docs/platos-kd.md) completed a real-checkpoint **192-training / 48-validation example, 48-step pilot**, plus a matched human-SFT-only control. Held-out human-summary token NLL was **2.5855 with KD versus 2.5907 with human SFT alone**, from 3.1329 before training. The 0.2% difference is descriptive, from one seed and only 547 validation target tokens; it does not establish a KD advantage or grounding improvement. The student adapter and reports are packaged in `artifacts/platos-kd-pilot-v1.zip`.

The [full-corpus run](docs/full-training.md) completed all 20,000 training records for three epochs, covering 3,750 optimizer steps and 60,000 record presentations. All 1,000 validation records were evaluated after each epoch. Human-summary validation NLL fell from 3.0127 to 2.1879 at the selected epoch-2 checkpoint. Best and final adapters, reports, and reproduction code were packaged locally in `artifacts/platos-kd-full20k-v1.zip`. The oracle evaluation measures answer content. A full-size human-only control and claim-level grounding evaluation remain open.

Adapter reload succeeded, but three held-out generation spot checks exposed repetition, an incorrect attribution, and a response hitting the generation cap. See the [full-run notes](docs/full-training.md) and `runs/platos-kd-full20k/qualitative-review.json`. The checkpoint requires further quality work despite improved NLL.

The [500-case LongMemEval-oracle evaluation](docs/longmemeval-oracle-evaluation.md) is now complete with a **local Gemma judge**, not the official GPT-4o grader. Summary answer-content accuracy was **19.6% trained versus 15.4% unchanged Qwen**; task-average scores were 26.65% versus 18.46%. Abstention worsened to 6.67% from 40%, multi-session performance declined, and repetition increased. A small assistant audit found two clear local-judge errors among 16 inspected judgments, so the proxy gain needs independent confirmation. All predictions, local labels, and official-format exports are in `artifacts/longmemeval-oracle-local-evaluation-v1.zip`.

## Collected 20K training corpus

The [dataset card](docs/dataset-20k.md) describes the completed collection: **20,000 training records from six sources**, **1,000 validation records**, and **500 held-out LongMemEval cases**. Actual files are under `data/processed/mixed20k/`; source revisions, checksums, selection IDs, licenses, and audit results are included. A portable package is saved at `artifacts/mixed-grounded-summary-20k-v1.zip`.

The training records include 987 human QMSum summaries, 17,545 QA-reward examples, and 1,468 RAGTruth grounding examples. These are query/evidence records with distinct supervision types, not 20,000 gold summaries. Teacher-generated summary targets remain prohibited. The collection includes non-commercial research datasets.

## What runs now

Implemented: dataset collection/adapters, prompt isolation, leakage audits, common-text boundary alignment, Procrustes fitting, exact Gemma text-prefix loading, cached native hidden states, Qwen LoRA training, and a matched pilot control. CPU/CUDA parity and gradient tests have passed. Semantic grounding evaluation, citation training, QA-reward adaptation, and GOLD integration remain planned. The trainers use plain human summary text. Full-corpus execution and completion are recorded separately in `runs/platos-kd-full20k/`.

Python 3.11+:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m grounded_summary validate-config configs/study.json
.\.venv\Scripts\python.exe -m grounded_summary demo --output artifacts/demo.json
.\.venv\Scripts\python.exe scripts/verify.py
```

Normalize files obtained from the official sources, without downloading models:

```powershell
python -m grounded_summary prepare-longmemeval --input data/raw/longmemeval_oracle.json --output data/processed/longmemeval.test.jsonl
python -m grounded_summary prepare-ragtruth --sources data/raw/source_info.jsonl --responses data/raw/response.jsonl --output data/processed/ragtruth.jsonl
python -m grounded_summary prepare-qmsum --input data/raw/qmsum.train.jsonl --split train --output data/processed/qmsum.train.jsonl
python -m grounded_summary audit data/processed/qmsum.train.jsonl data/processed/longmemeval.test.jsonl
```

`audit` rejects duplicate examples or reused groups/documents across splits. Run it on train, validation, and test files together. Raw data, checkpoints, and generated artifacts are ignored. Dataset files are packaged separately; downloaded base-model weights stay in `.cache-kd/` and are excluded from deliverables. See [the KD instructions](docs/platos-kd.md) for the tested runtime versions, commands, memory strategy, and pilot results. LongMemEval stayed outside training and checkpoint selection; its separate local oracle evaluation is documented above. Official GPT-4o grading remains pending.
