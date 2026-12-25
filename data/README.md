# Battery data and evaluation protocol

[Back to the experiment guide](../README.md)

## Acquire the original files

Download the original files from their providers, observe the applicable access and redistribution conditions, and extract the archives locally. Both collections are needed for the reference build.

- [CALCE Battery Data, University of Maryland](https://calce.umd.edu/battery-data) — select the four CS2 cells below. Keep their individual Arbin workbooks in separate cell directories.
- [NASA Ames Li-ion Battery Aging Datasets](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) — extract the four original MATLAB files. Each contains a variable named after the cell, with a cycle field containing charge, discharge and impedance events.

The [raw file inventory](../preprocessing/raw_A1.csv) gives the exact names and SHA-256 hashes for 106 XLSX files and four MAT files. Keep the original bytes, including all workbooks listed for each cell. Resaving, renaming or converting files can break this check. Only the inventory is distributed here.

```text
data/raw/
  CALCE/
    CS2_35/    (25 .xlsx files)
    CS2_36/    (26 .xlsx files)
    CS2_37/    (27 .xlsx files)
    CS2_38/    (28 .xlsx files)
  NASA/
    B0005.mat
    B0006.mat
    B0007.mat
    B0018.mat
```

Create these directories when placing the files. From the repository root, run the following commands once.

```bash
python preprocessing/experiment.py
python preprocessing/prepare_inputs.py
python preprocessing/analysis_hi.py
```

For data stored elsewhere, pass `--calce` and `--nasa` to the first command with the paths of the two dataset directories. Keep the default output location for the correlation analysis. The first command refuses to overwrite an existing processed folder. Use a new working copy for a fresh build.

## Counts used in the paper

| Dataset | Cell | Registered records | Scored targets |
|---|---|---:|---:|
| CALCE | CS2_35 | 886 | 820 |
| CALCE | CS2_36 | 976 | 897 |
| CALCE | CS2_37 | 1,043 | 970 |
| CALCE | CS2_38 | 1,032 | 952 |
| NASA | B0005 | 168 | 144 |
| NASA | B0006 | 168 | 144 |
| NASA | B0007 | 168 | 144 |
| NASA | B0018 | 132 | 126 |

CALCE has 3,937 registered cycles and 3,639 scored targets. NASA has 636 discharge events and 558 scored targets. Counts refer to distinct targets before replication across seeds, configurations or models. The CALCE counts include incomplete test steps. Repeated workbooks are identified by their numerical channel data and counted once.

## Records and eligibility

The readers retain chronological order, cell, source file and source cycle or event. The stable key `target_id` joins measurements, windows and predictions. The variable `target` counts registered cycles within a cell. The display index `valid_cycle_index` counts scored targets only. Gaps in original time remain part of the history.

**CALCE.** The Arbin reader uses the Channel worksheet with test and step times in seconds, current in A, voltage in V, cumulative capacity in Ah and internal resistance in ohms. Steps 2, 4, 6 and 7 supply constant-current charging, constant-voltage charging, a resistance measurement and discharge, respectively. The two charge phases must be valid and ordered. The CC median current must be 0.49–0.61 A with voltage reaching at least 4.19 V. The CV median voltage must be 4.175–4.225 V, with final current above zero and at most 0.055 A. Capacity is the discharge counter at the end of step 7 minus its value at the start of the cycle. Discharge checks include the counter, timing, a median current of −1.17 to −1.03 A, a final voltage of 2.65–2.71 V, a subsequent step and agreement with integrated current within 0.0001 Ah.

**NASA.** Each discharge registers one record. Use the reported finite positive Capacity in Ah. A valid charge requires one intervening charge event and positive durations before and after the first upward crossing of 4.18 V in a valid segment. The reader segments the measured time, voltage and current traces and tracks when an impedance result becomes available. See [readers.py](../preprocessing/readers.py) and [sources.py](../preprocessing/sources.py) for the distinct dataset checks.

## Seven health indicators

| Field | Unit | CALCE | NASA |
|---|---|---|---|
| HI1 | s | CC charge duration | Charge duration before 4.18 V |
| HI2 | s | CV charge duration | Remaining charge duration after 4.18 V |
| HI3 | Ah/V | Maximum smoothed incremental capacity | Highest positive local incremental-capacity peak |
| HI4 | V | Voltage at HI3 | Voltage at HI3 |
| HI5 | V/s | Minimum successive discharge voltage slope | Same, on the longest valid discharge segment |
| HI6 | s | Time from 3.8 V to 3.4 V during discharge | Same thresholds |
| HI7 | Ω | Internal resistance at end of step 6, before discharge | Latest eligible charge-transfer resistance from impedance spectroscopy |

For CALCE, retain rising voltage points with increments above 10⁻⁶ V. Estimate dQ/dV at interval midpoints from median charging current and elapsed time. Smooth using local cubic fits over 15 points at their actual voltages. For NASA, integrate the charge current and interpolate charge on a 1 mV grid from the available lower bound at or above 3.90 V to 4.15 V. A 31-point cubic Savitzky–Golay filter precedes differentiation. HI3 and HI4 are a pair. The forecast target is discharge capacity. Its cycle-to-cycle difference in Ah is distinct from dQ/dV in Ah/V.

## Prediction time and missing observations

For target t, the history ends at the immediately preceding registered cycle. Build the forecast input before updating the history with t. Once t ends, determine its eligibility for scoring. A completed target can then inform later predictions.

- C and D indicate acceptable charge and discharge records. P indicates input readiness. V requires two adjacent valid records within the same segment. S selects P and V jointly.
- Up to eight historical vectors are kept. Repeat the earliest vector on the left to pad a short history. The eighth channel is zero on padding and one at occupied positions. Each input has shape (8, 8), ordered from oldest to newest.
- Last valid indicator values may be carried forward by at most three registered positions. One invalid discharge can be bridged in the history if features are available. It cannot supply a measured residual base. Missing complete vectors clear the history. Two consecutive invalid discharges reset the history before the next decision.
- NASA HI7 uses the latest eligible positive Rct obtained after charging and available by the applicable discharge. The next event timestamp sets its availability. The generic three-position fill limit does not apply to this channel.
- Nonpositive time gaps and nonconsecutive CALCE cycle numbers within a workbook also reset history. A file boundary or a pause longer than 24 hours alone does not trigger a reset. See [history_r2.py](../preprocessing/history_r2.py).

## Splits and scaling

Each outer split holds out one cell. Within the other three cells, each serves once as validation while two are used for fitting. Each dataset supplies 24 inner arrays and eight outer arrays. Only CALCE is used for joint search. The NASA outer fits reuse CALCE hyperparameters.

Fit feature means and population standard deviations on the fitting cells only. Count each source measurement once per feature, including reused impedance records. Use scale 1 for a standard deviation below 10⁻⁸. The position mask stays binary. The ModernTCN regression variants standardize the appropriate training target, capacity or signed increment. Restore predictions to Ah before adding a predicted increment to the preceding measured capacity. Baseline input preparation omits the previous capacity and increment and keeps test labels separate for scoring.

## Generated files and checks

- `data/processed/records.csv` contains source measurements, eligibility flags, exclusion details and the seven indicators.
- `windows.csv` stores the history keys, source ages, padding mask, previous capacity and eligibility flags. `targets.csv` holds only scored records. Q and base are in Ah and delta equals Q minus base.
- `files.csv`, `nasa_events.csv` and `coverage.csv` record provenance, event timing and counts. `splits/` contains fold membership, scaling statistics and compressed arrays.
- `prepare_inputs.py` compares the generated files against the reference checksums in [manifest.json](../experiments/inputs/manifest.json) and the model-specific registries. It installs inputs under `experiments/` and `baselines/data/`. The archived manifest also records historical provenance. The old project directories are unnecessary.
- The correlation code uses pairwise complete observations, average ranks for ties and additional NASA impedance sensitivity checks. Its primary HI7 analysis counts distinct impedance events. Same-cycle associations are descriptive.

If a raw file check fails, compare its name and digest with the inventory. If a split check fails, compare library versions and the serialized files. Changes in floating-point libraries or archive compression can alter byte-level checksums. Keep the original fingerprints intact when reproducing the paper.
