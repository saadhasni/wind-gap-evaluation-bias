# Second-coder guide (reliability check)

> **Status (2026-12-25):** this human check was not done. A blind AI re-coding was run instead
> (PROTOCOL.md, Amendment 4; results in `reliability_resolution.md`). The guide is kept as the
> record of the decision rules, which the AI re-run also used.

You check 12 papers on your own, answering five questions about each (C5 to C9). Then
`reliability.py` compares your answers with the first coding in `coding.csv` and reports
the agreement. Plan on 5 to 10 minutes per paper, about 1 to 1.5 hours in all.

## The one rule: code blind
Until you have finished all 12 papers and saved the sheet, do **not** open `coding.csv`,
`summary.md`, `screening.csv` or `pilot_coding.csv`, and do not ask anyone (including an AI
assistant) what a paper says. Read the papers yourself. If you open one of those files by
mistake, write that down in the `evidence` column for the paper you were on; it will be
reported.

## What to do for each paper
1. Open `survey/reliability_sample.csv` in Excel (or LibreOffice).
2. Open the link in the `link` column. Use the full-text (HTML) page or the PDF.
3. Press Ctrl+F and search for each of these words in turn. Read the sentences around
   every hit, and skim the data / pre-processing section and the results tables:
   - `missing`, `gap`, `NaN`, `null`, `outage`, `interrupt`
   - `interpol`, `remov`, `delet`, `fill`, `clean`, `outlier`, `abnormal`
   - `persistence`, `naive`, `random walk`
4. Fill in the five columns below with the exact words given (`yes`, `no`, ...). Anything
   you want to add goes after the value in brackets, for example `no ("a few")`.
5. In `evidence`, paste the sentence(s) your answers are based on. If there are none,
   write `none found`.

When all 12 are done, save as **CSV UTF-8** with the same file name, keeping the columns and
the row order.

## The five questions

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
- Percent agreement for C5 to C9.
- Every disagreement is listed. We then look at each one together with the paper, agree the
  right value, and use that value in the results. The kappa reported in the paper is the one
  from before this discussion.

## Running the script
From the repository folder, with the virtual environment active:

```
python survey/reliability.py
```

It prints the scores and writes `survey/reliability_results.md`. Or push the sheet and ask
for it to be run.
