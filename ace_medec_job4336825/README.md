# ACE on MEDEC: job 4336825

This repository contains the code and configuration used for the primary ACE experiment on MEDEC medical error detection. The model weights were fixed. Adaptation occurred through an external playbook updated by the Generator, Reflector, Curator, and BulletpointAnalyzer.

## Experiment summary

- Model: Gemma 4 31B Instruct
- Serving: local SGLang endpoint on two A100 GPUs
- Task: binary classification (`ERROR` or `CORRECT`)
- Training split: 2,189 MEDEC-MS notes
- Validation split: 574 MEDEC-MS notes
- Batch size: 1
- Reflection: up to five rounds
- Curation: after every training note
- Semantic analysis: `all-mpnet-base-v2`, cosine threshold 0.90
- Context length: 32,768 tokens
- Playbook budget: hard limit of 10,000 tokens
- Validation: before adaptation and every 500 training steps
- Submitted schedule: five epochs
- Reported run: one complete training pass; the job was stopped after entering 40 notes of the second pass
- Frozen downstream checkpoint: epoch 1, step 2,000

The hard token limit is a modification added for this experiment. The upstream ACE implementation supplies the token budget to the Curator but does not guarantee that the saved playbook remains below it. In this repository, `src/ace/ace.py` applies deterministic pruning after curation and semantic merging whenever the playbook exceeds 10,000 tokens. It prunes towards 9,500 tokens, ranking bullets by helpful-minus-harmful evidence, total evidence, and bullet age.

## Repository layout

```text
config/                     Experiment settings and path template
data/                       Data preparation notes; processed data are created locally
environment/                Core package versions used by the two Python environments
licenses/                   Apache 2.0 license for the ACE-derived source
results/                    Compact reference outputs and the frozen step-2,000 playbook
scripts/                    Preflight, SLURM launch, and result summary scripts
src/ace/                    ACE orchestration, roles, prompts, and playbook utilities
src/medec_full_official/    MEDEC adapter, strict scorer, data conversion, and run entry point
```

Raw MEDEC notes and Gemma model weights are not included.

## Source basis

The ACE source was based on the official repository at commit:

```text
bcb7cea0504afad6f55fec4845dd4864c9f9eee7
```

The files retained here are only those needed for this experiment. The main experimental changes are:

1. MEDEC CSV-to-JSONL conversion and strict `ERROR`/`CORRECT` scoring.
2. Local OpenAI-compatible clients pointing to SGLang.
3. Pre-adaptation validation with an empty playbook.
4. Deterministic hard playbook pruning at 10,000 tokens.

The ACE-derived source is distributed under Apache License 2.0. See `licenses/ACE_APACHE_2.0.txt`.

## Requirements

The run used two Python 3.12.13 environments:

- an ACE client environment for adaptation, scoring, sentence embeddings, and FAISS;
- a separate SGLang environment capable of serving Gemma 4.

The core package versions are recorded in:

- `environment/ace-requirements.txt`
- `environment/sglang-requirements.txt`
- `environment/runtime.txt`

The SGLang environment used commit `3f1694f5e0feb1590c2bc9ee031133fb3edc346a` and Transformers 5.12.1, which recognised the model type as `gemma4`.

## Data setup

Obtain the official MEDEC-MS training and validation CSV files. The expected row counts and source checksums are listed in `data/README.md`.

Create the local path file:

```bash
cp config/paths.example.env config/paths.env
```

Edit `config/paths.env` and set:

- `SGLANG_PY`
- `ACE_PY`
- `MODEL_PATH`
- `TRAIN_CSV`
- `VAL_CSV`
- `HF_HOME`

The model path should point to a local snapshot of `google/gemma-4-31B-it`. The snapshot used in the experiment was:

```text
518276fb130dc81caf9a4f772e65e63ef2526493
```

## Run on SLURM

Submit from the repository root:

```bash
mkdir -p logs
sbatch scripts/run_job4336825.sbatch
```

The batch script performs the following steps:

1. loads CUDA 12.6.2;
2. converts the MEDEC CSV files into ACE JSONL inputs;
3. checks row counts, parser dependencies, model context, and hard-pruning code;
4. starts Gemma 4 through SGLang with tensor parallelism across two GPUs;
5. waits for the local endpoint to become ready;
6. runs the empty-playbook validation baseline;
7. runs ACE offline adaptation with the settings in `config/experiment.json`;
8. saves checkpoints and detailed role logs under `results/job_<SLURM_JOB_ID>/`.

The prepared data are written to `data/processed/`. These files are ignored by Git because the MEDEC text is not redistributed here.

## Expected outputs

A run directory contains:

- the resolved runtime manifest;
- pre-adaptation validation output;
- periodic validation results;
- intermediate playbooks;
- Generator, Reflector, and Curator logs;
- bullet counts, token counts, and helpful/harmful attribution totals;
- the best and final playbooks.

Summarise a completed output directory with:

```bash
python scripts/summarize_results.py results/job_<SLURM_JOB_ID>
```

Depending on the exact save layout, the script can also be pointed at the nested `ace_run_*` directory.

## Reference results

The compact reference values are stored in `results/reference_metrics.json`.

| Stage | Correct | Accuracy | Bullets | Tokens |
|---|---:|---:|---:|---:|
| Empty-playbook baseline | 389/574 | 0.6777 | 0 | 61 |
| Step 500 | 387/574 | 0.6742 | 95 | 9,871 |
| Step 1,000 | 403/574 | 0.7021 | 92 | 9,769 |
| Step 1,500 | 407/574 | 0.7091 | 89 | 9,826 |
| Step 2,000 | 407/574 | 0.7091 | 89 | 9,908 |

The frozen playbook used for the later MS and UW evaluations is included as:

```text
results/epoch_1_step_2000_playbook.txt
```

## Reproducibility boundary

This repository reproduces the adaptation setup for job 4336825. It does not include:

- MEDEC clinical-note text;
- Gemma model weights;
- cluster-specific virtual environments;
- downstream MS-test or UW-test evaluation jobs;
- the complete high-volume role-call logs from the original run.

These exclusions do not alter the adaptation code or its recorded settings. Dataset checksums, package versions, model identity, reference metrics, and the selected playbook are included so that a rerun can be checked against the original experiment.
