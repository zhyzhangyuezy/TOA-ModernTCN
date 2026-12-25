# TOA-ModernTCN

Research code for *Lithium-ion battery capacity prediction using ModernTCN with TOA-inspired tuning and an additive residual pathway*.

The model estimates the signed change in discharge capacity from up to eight cycles of seven health indicators. It adds the estimate to the last **measured** capacity to predict the next discharge. Each new discharge supplies fresh capacity feedback. The evaluation covers four CALCE and four NASA cells.

## Where to start

- **Inspect the selected settings without downloading data.** Open [the full-precision configurations](parameters/calce/fold_parameters.csv) or run the validation command below.
- **Use the paper settings.** Prepare both datasets, then go directly to the outer experiments. The saved settings let you skip the joint search. Training weights are generated locally.
- **Repeat selection.** Run the optional search in a separate clean copy before training the outer models. Keep results from the two choices in separate folders.

## Installation

Run commands from the repository root. Use CPython 3.12 and a writable local filesystem. The programs use CPU workers. Start with two processes and increase `--workers` to match the available memory and CPU quota. Each training process uses one compute thread.

On Windows in PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the dependencies in the active environment. A CPU-only PyTorch installation is sufficient. If needed, install a compatible CPU build first using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
python -m pip check
python experiments/read_parameters.py
```

The last command should print `Validated parameter sets 8`. It checks four CALCE folds for each of two search methods. This command requires no raw data.

The [requirements](requirements.txt) pin the numerical data-processing stack and allow a range of PyTorch and XGBoost versions. Data preparation and input checks were tested on Windows with CPython 3.12.5, PyTorch 2.6.0+cpu and XGBoost 3.4.1. The original search and baseline runs recorded PyTorch 2.6.0+cu118 and the baselines used XGBoost 2.1.4. The recorded CALCE and NASA outer runs used PyTorch 2.14.1+cpu. These jobs executed on CPU in separate environments. Exact floating-point results can vary across builds. Keep one environment throughout the C, A/B and D runs. Preserve the line endings of the tracked source and configuration files because the checks include file hashes.

## Prepare the data

Follow the [dataset guide](data/README.md) for downloads, file names, eligibility rules, indicator definitions and split counts. Both datasets are required. Use the default data locations for the commands below.

```bash
python preprocessing/experiment.py
python preprocessing/prepare_inputs.py
python preprocessing/analysis_hi.py
```

The first command creates a **new** `data/processed/` directory and checks the split construction. The second checks all 64 split arrays and installs the inputs for each experiment. On the first successful run it installs 86 files. The third computes Spearman correlations and writes seven CSV files in `preprocessing/`. For an existing processed directory you can repeat the last two commands. Keep the original data and generated files out of version control.

## Check the experiment inputs

These commands check the prepared data, configurations and task counts without performing model fits.

```bash
python experiments/experiment.py check
python experiments/sensitivity.py check
python experiments/calce/run_main.py check
python baselines/experiment.py check
python experiments/nasa/experiment.py check
```

## Optional joint optimization

Skip this section to use the supplied parameters. The paired search has 12 independent seeds in each of four outer folds. TOA-inspired search and random search start from matching populations with 12 candidates and eight updates. Each strategy scores 108 candidates per run using two training seeds and re-evaluates the best three with five seeds in total. Each validation score uses all three inner folds. The [search space](experiments/space.json) covers two kernel lengths, channel width, learning rate and dropout. The search is computationally intensive. Check available disk space and quotas before starting.

```bash
python experiments/experiment.py run --workers 2
python experiments/experiment.py verify
python experiments/read_parameters.py
```

The search writes to `experiments/runs/formal/`. Repeating the same run command resumes compatible cached fits. Full verification needs the local search database. The supplied parameter handoff contains the selection records only.

Parameter lookup follows this order.

1. The directory specified by the environment variable `TOA_FORMAL`, if set.
2. The local `experiments/runs/formal/` directory, if present.
3. The archived [CALCE selection](parameters/calce/).

An incomplete local search directory takes precedence over the archive and will fail validation. Finish that search, or point `TOA_FORMAL` to the absolute path of `parameters/calce` in a clean working copy. A new search does not overwrite the archived settings.

## Outer experiments

### 1. CALCE residual model and kernel sensitivity

```bash
python experiments/calce/run_main.py run --workers 2
python experiments/sensitivity.py run --workers 2
python experiments/sensitivity.py verify
```

The main run trains 20 models for group C, one per held-out cell and training seed. The sensitivity study uses the inner validation sets and 360 fits for six kernel pairs. The pair (25, 25) is a diagnostic case outside the search space. All pairs retain the remaining settings from the selected TOA configuration for that fold.

### 2. Matched ablations and search comparison

Run group C first using this release. Use the same checkout and Python environment for A/B and D. You can reuse the archived search parameters without repeating the search. Copying an earlier project’s C run into this release will fail validation if the source hashes differ, even when the selected parameters match. Both checks below verify the group C environment and locked outputs.

```bash
python experiments/calce/run_ablation.py check
python experiments/calce/run_ablation.py run --workers 2
python experiments/calce/run_transfer.py check
python experiments/calce/run_transfer.py run --workers 2
```

| Group | Prediction and capacity information | Configuration |
|---|---|---|
| A | Direct capacity regression from indicators and mask | TOA-inspired |
| B | Direct regression with the latest capacity at the readout | TOA-inspired |
| C | Predicted increment added to the latest measured capacity | TOA-inspired |
| D | Same residual model as C | Random search |

The A/B and D programs reuse the locked C predictions. The file `run_transfer.py` evaluates group D on CALCE. The NASA study has a separate entry point.

### 3. Ten CALCE baselines

Finish the main C run first. The scoring program reads its output after locking baseline predictions. A custom C result directory can be specified through `CALCE_MAIN`, pointing directly to the completed `main` directory.

```bash
python baselines/experiment.py run --workers 2 --gpr-workers 1
```

The baseline runner selects and fits Ridge, Gaussian process regression, XGBoost, LSTM, BiLSTM, Attention-LSTM, TCN, Transformer, TCN-Transformer and DLinear. They use only indicator histories and the position mask. The [candidate grid](baselines/candidates.csv) contains 132 configurations. The [40 archived selections](parameters/baselines/selected.json) document the original fits. The runner performs its own selection. Limiting GPR concurrency reduces peak memory use.

### 4. NASA evaluation

```bash
python experiments/nasa/experiment.py run --workers 2
python experiments/nasa/experiment.py verify
```

Each of four NASA folds uses three training cells and one test cell. Groups A, B and C use all four CALCE TOA configurations. Ridge, GPR and Attention-LSTM use [fixed CALCE baseline settings](experiments/nasa/baseline_configs.json). The models are refitted on NASA without a new search. The six models give 352 fits in total.

## Results and interpretation

| Experiment | Default output to inspect |
|---|---|
| Correlations | `preprocessing/per_cell.csv`, `preprocessing/summary.csv` |
| Joint search | `experiments/runs/formal/fold_parameters.csv` |
| Sensitivity | `experiments/sensitivity_runs/formal/summary.csv` |
| CALCE main | `experiments/calce/runs/main/summary.csv` |
| A/B/C comparison | `experiments/calce/runs/core/table8.csv` |
| C/D comparison | `experiments/calce/runs/transfer/transfer.csv` |
| Baselines | `baselines/runs/formal/summary.csv` |
| NASA | `experiments/nasa/runs/nasa/table9.csv` |

Errors are computed separately for each fit. After averaging within cells, the four held-out cells receive equal weight. NASA configurations also receive equal weight within each test cell. The paper reports mean residual-model RMSE of 0.004954 Ah on CALCE and 0.016215 Ah on NASA. For the effect of the additive output pathway and increment target with matched capacity information, compare B with C. The ten baselines receive less information than C.

## Citation and acknowledgements

If you use this code, cite the manuscript title above, identify the repository revision and acknowledge the [original data providers](data/README.md). Relevant methods include [ModernTCN by Luo and Wang](https://proceedings.iclr.cc/paper_files/paper/2024/hash/86b1437c1e4c3b3c4debff98234a67e7-Abstract-Conference.html) and the [tardigrade-inspired algorithm by Yao et al.](https://doi.org/10.1016/j.neucom.2025.132380). The study uses a two-block adaptation of ModernTCN and a mixed-domain search inspired by TOA.

## License

The [MIT License](LICENSE) covers the contributors' original code and documentation. The CALCE helper in `preprocessing/calce7.py` acknowledges the supplied `extract_health_indicators.py` and preserves its source fingerprint. Original rights in pre-existing material remain with the respective holders. The CALCE and NASA data and third-party packages are subject to their own terms. The repository excludes raw and processed data, model weights, experiment caches and full prediction logs.
