# BW-SOLAR-PV-PRISM

**BW-SOLAR-PV-PRISM: Analytical Clear-Sky Radiative Decomposition, Multi-Scale Physics-FiLM Convolutional Ensembling, and Locally-Adaptive Split-Conformal Grid-Reserve Bounds**

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Paper:** BespokeWorks AI Scientific Verification Series Paper #223 (`BW_SOLAR_PV_PRISM_PREPRINT.pdf`, CC-BY-4.0)  
**Code License:** MIT (100% commercial-permissive models only)

## Headline Verified Results (Official NASA POWER 7-Site US SURFRAD Corpus, `2020-2024`, `1,129,380` Locked Test Evaluations)

- **Corpus:** `35` official verbatim NASA Langley Research Center POWER hourly UTC JSON archives (`CERES SYN1deg Ed. 4.1 + MERRA-2`, US Federal Public Domain) across `7` canonical NOAA SURFRAD US climate-zone sites (`306,936` hourly site-observations, SHA-256 pinned in `data/manifest_solar_pv_sha256.json`). NASA `CLRSKY_SFC_SW_DWN` and `SZA` are explicitly excluded.
- **Strict Zero-Leakage Splits:** `Train 2020-2022` (`5` In-Site stations: `BON, DRA, FPK, PSU, SXF`) -> 100% untouched full seasonal year `Cal-2023` -> Locked `Test-2024` across `In-Site 5` and completely unseen `Zero-Shot Spatial-OOD 2` (`TBL` 1689m Alpine CO & `GWN` Humid Subtropical MS) across `h = 1h, 3h, 6h`.
- **Point & Ramp Accuracy:** `#1/14` Pooled 3-Horizon Macro RMSE = **`75.48 W/m^2`** (`In-Site = 71.81`, `Zero-Shot OOD = 83.87`, **`+16.55%`** official Skill Score vs Smart Persistence `92.98 W/m^2`; `h=1h: 42.00 (+9.04%)`, `h=3h: 76.01 (+18.00%)`, `h=6h: 108.43 (+22.60%)`). RTX 4060 `SolarPhysicsFiLMNet` earns `29.4% / 13.7% / 11.6%` OOF SuperLearner weight.
- **Locally-Adaptive Split-Conformal Grid-Reserve Bounds:** `88.36%` empirical `90%` PI coverage (`89.29%` on top-20% severe ramps) at **`283.5 W/m^2`** macro Winkler score (**`-22.0%`** sharper than homoscedastic conformal `363.4 W/m^2`, daily-block Wilcoxon `p = 5.96e-296`), and **`93.80%`** one-sided `95%` spinning-reserve safety at **`104.0 W/m^2`** mean reserve requirement (`-9.1%` vs homoscedastic `114.5 W/m^2`, Res95 Pinball `8.21` vs `10.22`, `p = 1.09e-117`).
- **OP-16 Hostile Verification:** Bit-exact `0.000000e+00` drift under live hostile `+1e9` future-timestep corruption across all tabular views, 24h sequence/FiLM tensors, and PyTorch `SolarPhysicsFiLMNet`; 5-seed shuffled-target null `mean k_t* R^2 = 0.00194`; exact `0.000e+00` independent zero-shared-code float64 NPZ replay drift across `126` model-slice evaluations; `6/6` clean-shell `pytest -v test_solar_pv_op16.py` PASS.

## Reproducing End-to-End

```bash
python fetch_nasa_power_solar.py
python run_solar_pv_prism.py
python generate_solar_pv_report_and_plots.py
pytest -v test_solar_pv_op16.py
```

![BW-SOLAR-PV-PRISM 300-DPI Dashboard](results/bw_solar_pv_prism_dashboard.png)
