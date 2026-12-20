# Data sources

None of the raw data is stored in this repository (git is a poor fit for large binary files,
and every source below is already openly archived under its own persistent identifier). This
file tells you exactly where to get each record and where to put it. All paths are relative
to the repository root (the folder containing the scripts).

---

## D1 — ZephIR 300 offshore lidar, Borssele Alpha (contiguous control)

- **Source:** Royal Netherlands Meteorological Institute (KNMI) Data Platform
- **Dataset:** the ZephIR wind lidar **1-second** product for the TenneT North Sea platforms
  (`windlidar_nz_wp_platform_1s`, version 1), platform **Borssele Alpha (BSA)**. Despite the
  "1s" name, each row is one full 11-height profile scan, roughly every 17 s; the loader
  averages these onto a 1-minute grid.
- **License:** CC-BY-4.0
- **Files used (6 days, 21–26 November 2019):**
  ```
  ZephIR_windlidar_BSA_1s_201911210000_201911212350_v1.CSV
  ZephIR_windlidar_BSA_1s_201911220000_201911222350_v1.CSV
  ZephIR_windlidar_BSA_1s_201911230000_201911232350_v1.CSV
  ZephIR_windlidar_BSA_1s_201911240000_201911242350_v1.CSV
  ZephIR_windlidar_BSA_1s_201911250000_201911252350_v1.CSV
  ZephIR_windlidar_BSA_1s_201911260000_201911262350_v1.CSV
  ```
- **How to get it:** download these six files **manually** from the KNMI Data Platform
  (https://dataplatform.knmi.nl/dataset/windlidar-nz-wp-platform-1s-1). They are **not** downloaded by `knmi_auto.py`, which
  fetches only the 10-minute product for the six other platforms below.
- **Where it goes:** the repository root, next to the scripts (not a subfolder). The
  loader matches `ZephIR_windlidar_*.CSV` case-insensitively.

## D2 — WFIP3 buoy Doppler lidar, "Buoy 130" in the paper (few long gaps)

- **Source:** U.S. Department of Energy Wind Data Hub, WFIP3 campaign, buoy lidar
  (`buoy.lidar.z01.a0`, netCDF, 10-minute)
- **License:** public domain
- **Dates used:** 2024-01-19 to 2024-07-07. 152 daily files; 19 days in this range have no
  file on the archive (2024-03-10 to 03-13, 03-19, 03-20, 03-23, 03-26, 03-27, 04-01,
  04-06 to 04-08, 04-13, 04-14, 04-20 to 04-23).
- **How to get it:** https://wdh.energy.gov/ (search "WFIP3 buoy lidar z01"). Download the
  `a0` netCDF files for the dates above.
- **Where it goes:** `buoy_data/`, one file per day, named `buoy.lidar.z01.a0.YYYYMMDD.HHMMSS.nc`.
- **Duplicate file note:** a browser re-download may create a copy such as
  `buoy.lidar.z01.a0.20240403.000000 (1).nc`. The author's folder contains exactly this
  byte-identical duplicate; the loader removes duplicate timestamps, so it is harmless, but it
  can be deleted.

## D3 — Onshore turbine anemometer (many short gaps)

- **Source:** Y. Ding, "Wind Time Series Dataset," Zenodo, 2021,
  https://doi.org/10.5281/zenodo.5516539
- **License:** CC-BY-4.0
- **File used:** `Wind Time Series Dataset(10min).csv`, 2014-10-07 01:20 to 2015-10-06 23:50
  (39,195 rows, 10-minute). The hourly file in the same record is not used.
- **Where it goes:** `onshore/` (exactly one `*10min*.csv` file).

## D4 — SDWPF wind farm SCADA, turbine 24 (literature record)

- **Source:** J. Zhou et al., "SDWPF: A Dataset for Spatial Dynamic Wind Power Forecasting
  over a Large Turbine Array," figshare, version 2, https://doi.org/10.6084/m9.figshare.24798654.v2
  (described in Scientific Data 11, 2024, https://doi.org/10.1038/s41597-024-03427-5).
  This is the Baidu KDD Cup 2022 dataset used by several studies in the literature survey.
- **License:** none is given on the figshare record; cite the dataset and the paper.
- **File used:** `sdwpf_245days_v1.csv` (334,304,460 bytes; figshare MD5
  `8f0cc58c4b0d0fb809824035d05b4e76`), 134 turbines, 245 days at 10 min.
- **Series:** nacelle wind speed `Wspd` of turbine 24, the turbine whose share of invalid
  wind speeds is the median of the 134 (rule in `dataset_adapters.sdwpf_median_turbine`).
  Invalid = missing, outside 0–45 m/s, or `Wdir` outside ±180° or `Ndir` outside ±720°
  (the dataset authors' abnormal-value rules that concern wind rather than power).
- **Calendar:** the file has day numbers, not dates; the loader places day 1 on 2020-01-01.
  Only time differences are used, so the choice does not affect any result.
- **Where it goes:** `sdwpf/sdwpf_245days_v1.csv`.

## D5 — Turkish wind turbine SCADA (literature record)

- **Source:** B. Erisen, "Wind Turbine Scada Dataset," Kaggle, 2018,
  https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset. Used by several
  studies in the literature survey.
- **License:** see the Kaggle record.
- **File used:** `T1.csv`, one turbine, 2018-01-01 00:00 to 2018-12-31 23:50 at 10 min,
  50,530 rows (2,030 of 52,560 timestamps missing). Column `Wind Speed (m/s)`.
- **Checksums:** SHA-256 `f92c33c1cc199756b759fec251eeddc506f35d6a9e47ede034fc3e339a7c46d5`
  with Windows line endings (3,971,851 bytes) or
  `19837d3b1bfa20089e23093a51965b30ba2fe3125bfb96285ca25d213b8bdba8` with Unix line
  endings (3,921,320 bytes). The loader reads either.
- **Where it goes:** `turkey_scada/T1.csv`.

## Additional records (six KNMI platforms, for replication and injection)

- **Source:** KNMI Data Platform, `windlidar_nz_wp_platform_10min`, version 1
  (https://dataplatform.knmi.nl/dataset/windlidar-nz-wp-platform-10min-1)
- **License:** CC-BY-4.0
- **How to get it:** register for a free API key at https://developer.dataplatform.knmi.nl/,
  set it as the `KNMI_API_KEY` environment variable (see main README), then run
  `knmi_auto.py`. For each platform it takes the longest unbroken run of daily files, capped
  at 150 days.
- **Where it goes:** downloaded automatically into `knmi_bsb/`, `knmi_hkn/`, `knmi_hkwa/`,
  `knmi_hkwb/`, `knmi_hkza/`, `knmi_hkzb/` next to the script.
- **Date ranges used (150 daily files each):**

  | Platform | First day | Last day | Lidar unit |
  |---|---|---|---|
  | BSB  | 2020-06-13 | 2020-11-09 | 733 |
  | HKN  | 2023-08-09 | 2024-01-05 | 1150 |
  | HKWA | 2023-11-12 | 2024-04-09 | 1288 |
  | HKWB | 2025-07-21 | 2025-12-17 | 2266 |
  | HKZA | 2024-07-17 | 2024-12-13 | 934 |
  | HKZB | 2024-12-12 | 2025-05-10 | 973, then 1150 from 2025-03-18 |

  The HKZB record contains a lidar unit change on 2025-03-18 (that day's file has only 11
  rows). Per-record spans, missing fractions and segment counts are produced by
  `make_knmi_table.py` (`knmi_record_statistics.csv`).

---

## Fill values and masking

Raw KNMI files encode missing readings as `9999` (or `9999.000`); `knmi_adapter.py` masks any
value >= 100 m/s or < 0 to `NaN` before processing. Height-specific instrument flags mean a given
measurement level can be missing while the instrument's overall status flag reports normal
operation. `make_knmi_table.py` reports, per record, the number of such bad intervals and the
longest clean run with and without them (Section II-B of the paper).

## Storage note

`gap_profile_rows.csv` (the full per-row error output behind Table VII and Fig. 2, roughly
60 MB) is not included in this repository or in its Zenodo archive, because it exceeds
GitHub's soft size limit. `run_gap_profile.py` regenerates it; the summary tables it feeds
(`gap_profile_table7.csv`, `gap_profile_summary.csv`) are included.
