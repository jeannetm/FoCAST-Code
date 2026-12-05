# Reconstructed raw-data preprocessing

This directory reconstructs the raw-data-to-modeling-panel workflow used for the FoCAST fisheries experiments from the archived build artifacts and frozen panel audits preserved with the study. The original standalone preprocessing script was not preserved, so this code is intentionally described as a **reconstruction**, not as the original source file. The reconstructed catch and SST steps have now been validated directly against the frozen publication panel.

The scientific choices that are recoverable from the frozen artifacts are encoded directly:

- ICES DATRAS **Q1** CPUE-per-length-per-haul data are used for survey biomass.
- FishBase length-weight coefficients use total length in centimeters and `W = a L^b` in grams. DATRAS millimeter length classes are converted to centimeters before applying the formula.
- Species biomass is reconstructed per haul in kg/hour and averaged over **all valid Q1 hauls** in an area-year; valid hauls where the species is absent therefore contribute zero.
- ICES nominal catch divisions map to DATRAS areas as `27.4a -> {1,3}`, `27.4b -> {2,4,7}`, `27.4c -> {5,6}`.
- Historical Nominal Catches are used through 2005 and Official Nominal Catches from 2006 onward. The frozen panel identifies the latter source as `official_2006_2024`.
- Historical `<0.5` catch cells are represented by `0.25` tonnes. Official confidential `0 c` cells are retained as zero in the reported series and flagged; the strict aggregate is missing when a confidential cell occurs.
- SST uses **ERSSTv6** over the frozen 169-rectangle DATRAS survey footprint included as `sst_footprint_frozen.csv`. Each rectangle is represented by its mean Q1 haul location and weighted in proportion to `cos(latitude)` within area. Monthly SST is bilinearly interpolated to each footprint point; at coastal points, masked land-corner weights are discarded and the remaining ocean-corner weights are renormalized.
- Biomass in year `r` is aligned with annual catch and SST from year `r-1` for the forecasting inputs.
- The final panel screen uses development-period information only: over 1983-2018, catch coverage must be at least 90%, SST must be complete, and each series must have at least five positive-biomass years and five positive-catch years. The frozen study retains 224 of 273 candidate species-area series.

## What is and is not distributed

The raw DATRAS, ICES catch, ERSST, and FishBase-derived coefficient files are third-party data and are **not** redistributed here. Obtain them from their original providers and keep their original terms/licences. The repository does include `species_code_mapping.csv`, the 39 ICES/ASFIS three-letter codes used to map the official catch file to Latin names. Provide a local FishBase coefficient CSV with columns `Species`, `FishBase a`, and `FishBase b`; the exact coefficient table used in the study is not relicensed under this repository's MIT licence.

The frozen full analysis panel is also not distributed. Its SHA-256 remains the publication verification target:

`810f9f6ce0506c6204a064c4e34e83a59a4046a70975dbec483c85c911f6cda4`

The legacy panel additionally contains `sst_damir_point_ersst_c`, an auxiliary point-SST diagnostic that is not used by the released forecasting code. Its exact original point definitions were not preserved in the archived preprocessing notes, so the reconstructed pipeline focuses on the `sst_footprint_c` field actually used by FoCAST. Consequently, a newly reconstructed CSV is not expected to be byte-identical to the legacy full panel merely because the experiment-used fields match.

## Inputs

Typical local files from the original study were:

```text
raw/
  CPUE per length per haul per hour_2026-10-20 10_50_01.csv.zip
  Unaggregated trawl and biological information_2026-10-20 11_55_57.csv
  ICES_1950-2010.csv
  ICESCatchDataset2006-2024.csv
  ersst.v6.1850-last.nc
  fishbase_biomass_coefficients_39_species.csv
```

DATRAS biomass input should be the **CPUE per length per hour and swept area** product, which contains the standardized `CPUE_number_per_hour` field used by the frozen biomass construction. The archived study also used the **Unaggregated trawl and biological information** exchange-data CSV. That file contains an `HH` haul section followed by an `HL` length section; pass the extracted CSV with `--haul-data` so all valid Q1 hauls, including zero-catch hauls that may be absent from the CPUE species-length table, contribute to the biomass denominator and survey footprint. The validated exchange snapshot reproduces the frozen footprint exactly: 14,233 valid Q1 hauls across the same 169 statistical rectangles over 1983-2024.

## Run the preprocessing

Install the extra preprocessing dependencies:

```bash
pip install -r preprocessing/requirements.txt
```

From the repository root:

```bash
python -m preprocessing.build_biomass \
  --datras "raw/CPUE per length per haul per hour_2026-10-20 10_50_01.csv.zip" \
  --haul-data "raw/Unaggregated trawl and biological information_2026-10-20 11_55_57.csv" \
  --coefficients raw/fishbase_biomass_coefficients_39_species.csv \
  --out-biomass outputs/preprocessing/biomass.csv \
  --out-footprint outputs/preprocessing/sst_footprint.csv

python -m preprocessing.build_catch \
  --historical raw/ICES_1950-2010.csv \
  --official raw/ICESCatchDataset2006-2024.csv \
  --out outputs/preprocessing/catch.csv

python -m preprocessing.build_sst \
  --ersst raw/ersst.v6.1850-last.nc \
  --out outputs/preprocessing/sst.csv

python -m preprocessing.build_panel \
  --biomass outputs/preprocessing/biomass.csv \
  --catch outputs/preprocessing/catch.csv \
  --sst outputs/preprocessing/sst.csv \
  --out outputs/preprocessing/modeling_panel_reconstructed.csv \
  --screen-out outputs/preprocessing/panel_screen.csv
```

`build_panel` asserts that the frozen rules retain 224 series. If an updated upstream source snapshot or a naming mismatch changes the screen, it fails rather than silently producing a different experimental panel. Use `--no-assert-series-count` only for diagnosis.

## Verification

If you have the exact frozen publication panel locally:

```bash
python -m preprocessing.verify_panel data/modeling_panel_main_224series_1983_2024.csv
```

For a reconstructed panel, compare the shared experiment-used fields numerically against the frozen panel:

```bash
python -m preprocessing.verify_panel \
  outputs/preprocessing/modeling_panel_reconstructed.csv \
  --reference data/modeling_panel_main_224series_1983_2024.csv
```

The verifier reports the exact SHA-256 match separately from structural and shared-field equality.

## Validated source snapshots

The following source files were validated directly against the frozen publication panel:

- ICES DATRAS CPUE per length per haul per hour ZIP (`CPUE per length per haul per hour_2026-10-20 10_50_01.csv.zip`): SHA-256 `a6149f92a26b9c8de6e7806e6ae2b0e69b9c1bc247dfbf416177a66536c85267`
- ICES DATRAS unaggregated exchange CSV (`Unaggregated trawl and biological information_2026-10-20 11_55_57.csv`, HH+HL): SHA-256 `825531d7a3f28f78f85fb1ceadc861420cdda3cf9803bb0c0ed34633b06cbfee`
- ICES Historical Nominal Catches 1950-2010 CSV (`ICES_1950-2010.csv`): SHA-256 `48856ca0236b398b9a6d70490313c4882cdcc108fd92e1b323165426e0146291`
- ICES Official Nominal Catches 2006-2024: SHA-256 `e30f8bb55130d91d2089f139628f3cf6ce678e7de0f5a89d9753f721de9b4b1c`
- NOAA ERSSTv6 monthly NetCDF: SHA-256 `afe81239648e7ececb4bf85a5d0791bc824dd3624f6ac2d6e86bf756d47d8c73`

## Validation against the frozen panel

Using the exact historical ICES 1950-2010 CSV, the reconstructed historical aggregation reproduces all 2,369 unique species-region-year catch values used in the panel for 1983-2005, all historical partial-data flags, and all 103 lagged 1982 catch values used by the 1983 panel rows. In this source, `-` denotes a reported zero, `.` denotes a missing country cell, and `<0.5` is represented by 0.25 tonnes. Using the exact official ICES 2006-2024 catch file, the reconstructed official aggregation reproduces all 103 species-region official-catch series in the frozen panel for 2006-2024, including the reported/strict confidentiality behavior. The validated DATRAS exchange snapshot reproduces the frozen 169-rectangle haul footprint exactly, including every area-year valid-haul count. Using the exact standardized CPUE-per-length-per-hour ZIP together with the recovered FishBase coefficients and valid-haul denominator, the reconstructed biomass step reproduces all 9,408 frozen-panel biomass values to floating-point precision. It also reproduces every `n_positive_hauls` and `mean_positive_haul_kgph` value. The standardized CPUE product is therefore used directly rather than reimplementing DATRAS exchange-to-CPUE raising rules. Using the archived footprint and the ERSSTv6 NetCDF used in the study, the recovered masked-bilinear interpolation reproduces the frozen area-level SST series to machine precision in both open-water and coastal validation cases.
