# FoCAST: Counterfactual Explanations as Future Action Sequences for Time Series Forecasting

This repository contains the code and frozen experimental configuration for the FoCAST paper.

FoCAST generates temporally constrained future action sequences for multi-horizon forecasting while keeping observed history and future non-actionable context fixed. The publication experiments compare gradient-based SLSQP with a matched-budget genetic algorithm (GA) on North Sea fisheries forecasting.

## Repository layout

```text
preprocessing/
  README.md            # reconstructed raw-data-to-panel workflow and verification
  build_biomass.py
  build_catch.py
  build_sst.py
  build_panel.py
  verify_panel.py
focast/
  training.py          # forecasting/data-frame construction and frozen model definitions
  core.py              # hard-feasible decoder, model replay, autodiff, SLSQP
  ga.py                # frozen GA implementation
scripts/
  train_development_models.py
  train_temporal_models.py
  run_slsqp.py
  run_ga.py
  historical_plausibility.py
config/
  frozen_config.json
data/
  selected_series.csv
  README.md
calibration/
  calibration_metadata.json
results/
  forecasting_summary.csv
  slsqp_summary.csv
  ga_seed_summary.csv
  plausibility_summary.csv
```

This repository contains the publication code and reproducibility materials only; manuscript sources are not included.

## Environment

The frozen publication runs used:

- Python 3.11.18
- NeuralForecast 3.3.0
- PyTorch 2.14.1

The original Python 3.11 environment additionally constrained NumPy to `>=1.26,<3.0`, pandas to `>=2.2,<3.0`, and statsmodels to `>=0.14,<0.15`. Their exact installed patch versions were not recorded. The release also constrains SciPy to the Python-3.11-compatible 1.17 series to avoid future solver-version drift.

Install the required packages with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the closest reproduction, use Python 3.11 and the constraints in `requirements.txt`. Generated metadata files record the core runtime environment used by each run.

## Data

The experiments use the prepared panel `data/modeling_panel_main_224series_1983_2024.csv`, containing 224 species-area series over 1983-2024. The panel combines biomass information derived from ICES DATRAS, commercial catch, and ERSSTv6 sea-surface temperature, with FishBase length-weight coefficients used in the biomass construction.

The frozen analysis panel and third-party raw data are not distributed. A reconstructed raw-data-to-panel workflow is provided under `preprocessing/`, together with the recovered 169-rectangle SST footprint, ICES species-code mapping, and a verifier for the frozen panel checksum and shared modeling fields. The original standalone preprocessing script was not preserved, but the DATRAS/FishBase biomass reconstruction, historical and official catch aggregation, and ERSSTv6 interpolation have all been validated directly against the frozen panel. See `preprocessing/README.md` and `data/README.md`.

The eight species-area series used for the counterfactual experiments are fixed in `data/selected_series.csv`. The exact frozen panel remains the most direct route to reproducing the reported numbers; the preprocessing code supports rebuilding the experiment-used fields from locally obtained upstream data and auditing them against that frozen panel.

## Reconstructing the analysis panel

Raw DATRAS, ICES catch, ERSSTv6, and FishBase-derived coefficient files must be obtained from their original providers and are not relicensed here. The reconstruction commands, frozen 1983-2018 eligibility rules, 224-series assertion, and checksum/shared-field verification are documented in `preprocessing/README.md`.

## Frozen forecasting protocol

The forecasting models are N-BEATSx, N-HiTS, TiDE, and GRU. All use:

- 12-year input window;
- 3-year forecasting horizon;
- future catch and SST as time-varying inputs;
- one-hot species and area indicators;
- MSE training loss and MAE validation loss;
- at most 1,500 optimization steps;
- learning rate 1e-3;
- validation checks every 50 steps;
- early-stopping patience 10;
- six-year internal validation window;
- per-series standard scaling.

The temporal-evaluation seeds are frozen to N-BEATSx=2, N-HiTS=1, TiDE=2, and GRU=3. The final TiDE configuration used in the paper is encoded directly in `focast/training.py` with `layernorm=False`; no post-training repair step is required.

## Running the publication workflow

The commands below assume that the exact frozen panel is available at `data/modeling_panel_main_224series_1983_2024.csv` and matches the SHA-256 checksum in `data/README.md`. A fresh clone without that panel cannot regenerate the reported experimental results.

Run all commands from the repository root and in the order shown: later stages consume outputs produced by earlier stages.

### 1. Development-origin forecasters

Origins 2014 and 2015 are used only for pre-evaluation model/configuration work.

```bash
python -m scripts.train_development_models \
  --data data/modeling_panel_main_224series_1983_2024.csv \
  --out outputs/development_models \
  --accelerator auto
```

With the frozen panel available, a lightweight data/frame check can be run first:

```bash
python -m scripts.train_development_models --dry-run --out outputs/development_dry_run
```

This dry run validates the panel/frame construction only; it does not create the trained development models or the origin-2014 training panel required by the SLSQP stage.

### 2. Temporal-evaluation forecasters

```bash
python -m scripts.train_temporal_models \
  --data data/modeling_panel_main_224series_1983_2024.csv \
  --out outputs/temporal_models \
  --accelerator auto
```

This fits the frozen architectures/seeds at origins 2018, 2019, 2020, and 2021 and writes the checkpoints consumed by the SLSQP and GA stages.

### 3. SLSQP counterfactual evaluation

```bash
python -m scripts.run_slsqp
```

The publication configuration uses eight deterministic starts, 200 SLSQP iterations per start, automatic differentiation for the objective and target-constraint Jacobians, and a final-horizon validity tolerance of 1e-6.

### 4. Matched-budget GA comparison

```bash
python -m scripts.run_ga
```

Each of five GA replicates receives exactly the forward-model evaluation count consumed by the corresponding SLSQP case.

### 5. Historical plausibility analysis

```bash
python -m scripts.historical_plausibility
```

Historical plausibility is evaluated post hoc and is not included in the counterfactual objective or hard feasibility constraints.

## Frozen counterfactual configuration

The complete publication settings are recorded in `config/frozen_config.json`. Key values are:

- horizon H = 3;
- target difficulties kappa = {0.125, 0.35, 0.65};
- smoothness weight lambda_s = 0.25;
- annual log-catch change bounds = [-1.050, 1.086];
- SLSQP starts = 8;
- SLSQP max iterations = 200;
- GA population = 64;
- tournament size = 2;
- SBX crossover probability = 0.9, eta_c = 15;
- polynomial mutation probability = 1/3 per gene, eta_m = 20;
- elitism = 2;
- GA seeds = {1,2,3,4,5}.

## Reference results

Small summary files under `results/` contain key aggregate values reported in the paper. The primary temporal experiment comprises 384 cases: 4 forecasting models x 4 forecast origins x 8 series x 3 target difficulties.

SLSQP obtains 277/384 valid counterfactuals (72.14%). Across five matched-budget GA seeds, mean validity is 71.82% with sample SD 0.29 percentage points. Complete case-level agreement between SLSQP and all five GA replicates occurs for 380/384 cases (98.96%), and the median GA objective gap relative to SLSQP is +0.69%.

## Reproducibility notes

The code intentionally distinguishes the final temporal evaluation from development-stage solver and hyperparameter screening. The scripts in `scripts/` are the publication workflow; development-only exploratory scripts are not required to rerun the reported temporal analysis from the frozen prepared panel. The third-party raw datasets and the frozen panel are not distributed, but the recovered preprocessing logic is now included under `preprocessing/`. Exact byte-level reproduction still depends on the archived upstream source snapshots and on the auxiliary point-SST diagnostic, which is not used by the released forecasting code; use `preprocessing.verify_panel` to distinguish checksum equality from equality of the experiment-used fields.

Neural-network training can exhibit small hardware/backend differences. For maximum comparability, use one backend consistently across all model/origin runs and retain the metadata generated by the scripts.

## License

The FoCAST source code is released under the MIT License. Third-party datasets used in the experiments remain subject to the licenses and terms of their respective providers. The frozen analysis panel is not distributed with this repository.

## Citation

If you use this code, please cite the FoCAST paper. The final bibliographic entry will be added after publication.
