# Data used by the FoCAST experiments

The publication code expects the frozen analysis panel at:

`data/modeling_panel_main_224series_1983_2024.csv`

This panel is not distributed with the repository. The checksum below is provided to verify that a local copy is the exact file used for the reported experiments.

The file used for the reported experiments has SHA-256:

`810f9f6ce0506c6204a064c4e34e83a59a4046a70975dbec483c85c911f6cda4`

It contains 224 species-area time series spanning 1983-2024. The columns used by the released forecasting code include:

- `Latin`
- `Area`
- `CatchRegion`
- `Year`
- `log1p_biomass_index`
- `log1p_catch_lag1_reported`
- `catch_tons_reported`
- `sst_lag1_footprint_c`
- `sst_footprint_c`

The full frozen panel also contains provenance and auxiliary fields.

## Provenance

The analysis panel was constructed from the public sources cited in the paper:

- ICES DATRAS Q1 trawl/length-frequency data for the biomass index;
- FishBase species-specific length-weight coefficients;
- commercial catch from the ICES nominal catch datasets (Historical Nominal Catches 1950-2010 and Official Nominal Catches 2006-2024), using North Sea divisions 27.4a, 27.4b, and 27.4c; the panel maps 27.4a to DATRAS areas 1 and 3, 27.4b to areas 2, 4, and 7, and 27.4c to areas 5 and 6;
- NOAA ERSSTv6 sea-surface temperature.

A reconstructed raw-source-to-panel workflow is included under `preprocessing/`. It encodes the recovered DATRAS/FishBase biomass construction, ICES catch source precedence and species/area mapping, the frozen 169-rectangle survey footprint, masked-bilinear ERSSTv6 interpolation, one-year temporal alignment, and the frozen 1983-2018 panel-screen rules. The biomass, historical/official catch, and SST reconstruction steps have all been validated directly against the frozen panel. The original standalone preprocessing script and an auxiliary point-SST diagnostic were not preserved. Use the SHA-256 above for exact-file verification and `preprocessing.verify_panel` for shared-field comparisons.

The eight series used for counterfactual evaluation are listed in `selected_series.csv`.
