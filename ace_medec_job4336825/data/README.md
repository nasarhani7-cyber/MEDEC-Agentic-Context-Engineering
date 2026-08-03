# Data preparation

The MEDEC data are not redistributed in this repository. Obtain the official MEDEC-MS training and validation files and set their paths in `config/paths.env`.

Expected inputs:

- MEDEC-MS training: 2,189 rows
- MEDEC-MS validation: 574 rows
- Required columns: `Text` (or `Sentences`) and `Error Flag`

The SLURM script runs `medec_full_official.prepare_data` before model launch. This creates:

- `data/processed/train_all_2189.jsonl`
- `data/processed/val_all_574.jsonl`
- `data/processed/task_config.json`
- `data/processed/data_manifest.json`

Source checksums from the run used in the study:

- `ms_train.csv`: `abce3a65ec526cc092a394a0741dc2b667ca93b861f92127ca5b351bfe4a8a94`
- `ms_val.csv`: `7571aec311e2fb88d9084082af2323aa579d102e1d5e1a06faf930fe4fd3977d`

The converted JSONL checksums were:

- `train_all_2189.jsonl`: `103e9c0b4830cbe847e1d5bb62e5d01eb4472b8d2c7e07cb06db6f562d63dac3`
- `val_all_574.jsonl`: `0f59b74ba574f1a8a1b0285be92377d2cd45218711ccff30e2703c71c401f545`
