# Reliability check: results, resolution and changes to the coding

Date: 2026-12-25. Method: PROTOCOL.md, Amendment 4.

## What was done
- The author could not code the 12-study sample, so no human second coding was done.
- A second AI coding run coded C5 to C9 for the 12 studies in `reliability_sample.csv`.
  - The agent was new: it did not have the conversation in which the first coding was done.
  - It had only the 12 full texts, the decision rules and an empty sheet.
  - Output: `reliability_ai_rerun.csv`.
- The second run was scored against the first coding as it stood before any discussion, with
  `reliability.py` (`reliability_ai_rerun_results.md`).
- Every quote was checked against the full texts with `check_quotes.py`.
- The author checks by hand that the quotes for at least 4 studies appear in the published
  papers (still to do; see the end of this file).

This is consistency between two independent AI coding runs, not inter-rater reliability
between people.

## Agreement before resolution (12 studies)

| Item | Agreement | Cohen's kappa |
|---|---|---|
| C5 missing data mentioned | 11/12 (92 %) | 0.82 |
| C6 handling (reported or not) | 12/12 (100 %) | 1.00 |
| C9 persistence benchmark | 11/12 (92 %) | 0.00 (all but one value "no") |
| C7 amount reported | 11/12 (92 %) | not computed |
| C8 gap structure reported | 12/12 (100 %) | not computed |

Overall, 57 of 60 values agree (95 %).

## Quote check
- **Second run:** all 48 quotes are found verbatim in the full texts.
- **First coding, 12 sampled studies:** all 19 quotes found. Matching ignores ligatures and
  elisions marked with "..." or [ ].
- **First coding, all 60 studies:** 117 of 125 quote parts are found automatically. The other
  8 were checked by hand. All are in the texts but fail to match because of PDF
  text-extraction noise ("shi f t", broken lines, interleaved columns) or "naïve" written as
  "naive". One quote (study 48) joined two sentences without marking the omitted one; "..."
  was added.

## The three disagreements, resolved against the paper text

| Study | Item | First | Second | Resolved | Reason |
|---|---|---|---|---|---|
| 144 | C5 | yes (outliers) | no | **no** | Only outliers and "instrumental failure" are mentioned. No data are said to be missing. The rule counts missing data, not invalid values. |
| 139 | C9 | no | yes | **yes** | "Random Walk with Drift" is one of the compared models in Table 5. The rule counts random walk as persistence. |
| 28 | C7 | no | yes | **yes** | "The dataset contains a total of 50,530 observations, and 3497 data points were considered as outliers ... the rest of the dataset, i.e., 47,033 data points". This is a count of removed records. |

## Rules re-applied to all 60 studies
Each disagreement was checked for whether the same rule had been applied unevenly elsewhere.
The full texts were searched by keyword, and every hit was read.

- **C5, invalid values only:** studies that mention only outliers or abnormal values were
  coded both ways. Re-applying the rule changes study 91 to no, as well as 144.
  - Study 68 stays yes, because it names communication failures.
  - Study 26 stays yes, because it names non-numeric entries for maintenance periods.
  - Mentions of missing data that are only about other papers or about a model's internals
    (studies 4, 36, 76 and 143; 139 in the second run) were coded no in both runs. C5 is read
    as being about the study's own data.
- **C9, persistence in the results:** every study coded no was searched for persistence,
  naive and random walk. This found study 25, which has persistence ("PER") as baseline B5
  in its results tables, so it changes to yes. Its C10 also changes to yes: the paper states
  the improvement over "statistical methods (ARIMAX, PER)" as 16.8 to 27.1 %. The other hits
  were in the introduction or related work only.
- **C7, removed-record counts:** every study coded no was searched for a count or
  percentage next to missing, removed or outlier terms. Only study 28 (above) qualifies.
- C6 and C8 had no disagreements, and C6 did not change, so the *exposed* flag is unchanged.

## Changes to `coding.csv`

| Study | Item | Before | After |
|---|---|---|---|
| 91 | C5 | yes (abnormal values) | no (abnormal values only) |
| 144 | C5 | yes (outliers) | no (outliers only) |
| 28 | C7 | no | yes |
| 25 | C9 | no | yes |
| 25 | C10 | no | yes |
| 139 | C9 | no | yes |

## Effect on the survey results (n = 60)

| Item | Before | After |
|---|---|---|
| C5 missing data mentioned | 26 (43 %) | 24 (40 %, CI 29–53 %) |
| C7 amount reported | 2 (3 %) | 3 (5 %, CI 2–14 %) |
| C8 gap structure reported | 0 (0 %) | 0 (0 %) |
| C9 persistence baseline | 12 (20 %) | 14 (23 %, CI 14–35 %) |
| C10 skill vs persistence | 11 (18 %) | 12 (20 %, CI 12–32 %) |
| Exposed | 40 (67 %) | 40 (67 %) |

## Still to do by the author
Open the papers for studies 21, 28, 59 and 139 (links in `reliability_sample.csv`). Confirm
that the quoted sentences in `reliability_ai_rerun.csv` and in `coding.csv` appear in the
published versions. Record the result here.
