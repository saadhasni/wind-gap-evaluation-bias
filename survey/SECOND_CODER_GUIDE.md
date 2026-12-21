# Second-coder guide (reliability check)

You code 12 papers on your own, then `reliability.py` compares your answers with the first
coding in `coding.csv` and reports the agreement. The check only means something if your
answers are your own, so follow the one rule below.

## The one rule: code blind
Until you have finished all 12 papers and saved the sheet, do **not** open `coding.csv`,
`summary.md`, `screening.csv` or `pilot_coding.csv`, and do not ask anyone (including an AI
assistant) what a paper says. Read the papers yourself. If you open one of those files by
mistake, write that down in the sheet's `evidence` column for the paper you were on; it will
be reported.

## What to do
1. Open `survey/reliability_sample.csv` in Excel (or LibreOffice).
2. For each row, open the link in the `link` column and read the paper's data, method and
   results sections. You do not need to read the whole paper.
3. Fill in the columns below. Use the exact words given (`yes`, `no`, ...). Anything you
   want to add goes after the value in brackets, for example `no ("a few")`.
4. In `evidence`, paste the sentence(s) you based C5 to C9 on, with the section or page. If
   there is no such sentence, write `none found`.
5. Save as **CSV UTF-8** with the same file name. Keep the columns and the row order.
6. Run the script (see the end of this guide), or tell me it is done and I will run it.

About 15 to 20 minutes per paper is normal, so plan on 3 to 4 hours in all.

## The columns

**data_type**: where the wind data in the main experiment comes from.
`measured` (turbine SCADA, met mast, anemometer, lidar, wind-farm or grid-operator power),
`simulated` (for example the NREL WIND Toolkit), `reanalysis` (for example ERA5),
`benchmark` (a public benchmark set whose origin is not stated), or `not stated`. If
weather forecasts (NWP) are also used, still write the type of the wind data itself.

**time_step_min**: the time step of the data the model is trained on, in minutes (10-min
data is `10`, hourly is `60`). Write `not stated` if the paper does not say.

**C5_missing_mentioned**: does the paper mention missing data at all?
- `yes` if it mentions missing, absent, null or NaN values, gaps, data loss, incomplete or
  interrupted records, or communication or sensor outages, anywhere in the paper.
- `no` if it only talks about outliers, abnormal, wrong or noisy values without saying any
  data are missing. (Removing those values is still recorded in C6.)
- `no` if it says nothing about data quality at all.

**C6_handling**: what the paper does with missing or invalid data. One or more of:
- `not reported`: the paper gives no handling at all.
- `deletion`: rows, periods or records are removed (including removing outliers or
  abnormal values, because removing rows also leaves holes in the time series).
- `interpolation`: linear, spline, Lagrange, Newton or another interpolation.
- `model-based imputation`: a model fills the values (regression, k-NN, a neural network...).
- `fill`: forward fill, mean, zero, neighbour-turbine or climatological values.
- `gap-aware`: windows that cross a gap are dropped, or the series is split at gaps.
- `selection`: the authors pick a period or segment because it has few gaps.
- `other`: anything else (describe it in brackets).

If they use more than one, separate them with `;`, for example `deletion; interpolation`.
If the paper says data were "cleaned" or "pre-processed" but not how, write
`other (method not stated)`. That counts as reported for the agreement score.

**C7_amount_reported**: `yes` if the paper gives a number or a percentage of missing or
removed records (for example "2,052 records, 5.86 %"). Vague words such as "a few" or
"a small number" are `no`.

**C8_gap_structure**: `yes` if the paper gives the number of gaps or their lengths (for
example "most gaps are shorter than 1 h", or a histogram of gap lengths). Otherwise `no`.

**C9_persistence**: `yes` if a persistence forecast (the last observed value used as the
forecast, also called naive or random walk) is one of the methods compared in the results.
A mention in the introduction only is `no`.

## How the agreement is scored
- Cohen's kappa for C5, C6 and C9 (as set in `PROTOCOL.md`). For C6, only
  `not reported` against anything else is scored.
- Simple percent agreement for C7, C8, data type and time step.
- Every disagreement is listed. We then look at each one together with the paper, agree the
  right value, and use that value in the results. The kappa reported in the paper is the one
  from before this discussion.

## Running the script
From the repository folder, with the virtual environment active:

```
python survey/reliability.py
```

It prints the scores and writes `survey/reliability_results.md`.
