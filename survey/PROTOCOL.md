# Literature survey protocol: handling and reporting of data gaps in short-term wind forecasting studies

Version 1 fixed on 2026-12-15, before screening. Amendment 1 (2026-12-20) is at the end and
takes precedence where the two differ.

## Question
How do recent short-term wind speed and wind power forecasting studies handle missing data,
how often do they report it, and how often is their evaluation exposed to the gap-ignoring
shortcut studied in the paper (deleting missing values and building lagged inputs by counting rows)?

## Population
OpenAlex, journal articles (`type:article`) published 2021-2025, query on title and abstract:

    ("wind speed" OR "wind power") AND (forecasting OR prediction)
    AND ("short-term" OR "ultra-short-term" OR "very short-term")

## Sampling (version 1)
Records are put in a random order with a fixed seed and screened in that order until 60
studies are included. Every screened record and every exclusion reason is logged.

## Eligibility
Include if all hold:
- I1 Primary research that fits and evaluates a forecasting model for wind speed or wind power.
- I2 Forecast horizon of 24 h or less, on data with a time step of 1 h or less.
- I3 The model is trained and tested on a time series (measured, reanalysis or simulated; the type is coded).
- I4 Full text obtainable.

Exclude: reviews and surveys (E1); not in English (E2); not about forecasting a wind time series,
e.g. resource assessment, control, scheduling with forecasts as given input (E3); horizon or
time step outside I2 (E4); full text not obtainable (E5).

## Coding (one row per included study, with a verbatim evidence quote for each item)
| Item | Values |
|---|---|
| C1 Data type | measured (SCADA, met mast, lidar, buoy, plant output) / reanalysis or NWP / simulated / mixed |
| C2 Data availability | public named dataset / private / on request / not stated |
| C3 Time step | minutes |
| C4 Horizons | as stated |
| C5 Missing data mentioned at all | yes / no |
| C6 Handling method (multiple allowed) | not reported / deletion / linear or other interpolation / model-based imputation / forward, mean or climatological fill / gap-aware windows or segment splitting / other |
| C7 Amount of missing data reported | yes / no |
| C8 Gap structure reported (number or lengths of gaps) | yes / no |
| C9 Persistence benchmark included | yes / no |
| C10 Skill or improvement relative to persistence reported | yes / no |
| C11 Train/test split | chronological / random or shuffled / cross-validation without blocking / not stated |
| C12 Code available | yes / no |

Derived: a study is *exposed* if C1 is measured or mixed, C6 includes deletion or is not
reported, and the model uses lagged or windowed inputs. A study is *fully reported* if C5, C7
and C8 are all yes. Where a study states its period, time step and number of observations,
the implied share of missing data is computed and compared with what the study reports.

## Reliability
A co-author codes a random 20 % of the included studies (12 papers) independently, without
seeing the first coding. Agreement is reported as Cohen's kappa for C5, C6 (collapsed to
reported / not reported) and C9. Disagreements are resolved by discussion and the resolved
values are used.

## Amendment 1 (2026-12-20): open-access frame
Reason: the authors have no institutional access to the subscription papers, so the
version 1 random sample (which included subscription papers) could not be completed.
Only a pilot had been run under version 1: 100 records screened by title and abstract and
11 open-access studies coded. The pilot was used to test the coding sheet and is reported
separately (`pilot_coding.csv`); it is not part of the results.

Changes:
- The population was downloaded again on 2026-12-20 and frozen (`population.csv`, 2,510
  records; the 2026-12-15 download had 2,512 and was not kept).
- **Sampling frame:** records that OpenAlex marks as open access *and* whose full text can be
  retrieved through a publisher's own open-access download (MDPI, Frontiers, Copernicus,
  IEEE, arXiv) or through Elsevier's text-mining API. Full texts behind a bot-protection
  check are not retrieved. The composition of the frame and of the sample by publisher is
  reported next to that of the whole population.
- **Order:** `random.Random(20261220).shuffle` on the sorted OpenAlex ids of the frame.
  Records are screened in that order until 60 studies are included.
- Everything else (eligibility, coding, reliability) is unchanged.

Limitation to report: the results describe open-access studies whose full text can be
retrieved automatically, which over-represents some publishers. Subscription-only studies
are not covered.

## Outputs
`population.csv`, `frame.csv`, `screening.csv`, `coding.csv`, `pilot_coding.csv`, `summary.md`.

## Amendment 2 (2026-12-20): Elsevier route unavailable
Elsevier's API refused the authors' key ("Requestor configuration settings insufficient"),
which happens for accounts not linked to a subscribing institution. Records with the
`elsevier-api` route are therefore not retrievable. Included Elsevier records already screened
are logged as E5; from order 61 onwards, Elsevier records are skipped and logged as E5 without
screening. Screening continues in the same random order until 60 studies with full text are
included. The survey therefore covers open-access studies whose full text is published by MDPI,
Frontiers, Copernicus or IEEE, or posted on arXiv.

## Note on screening (2026-12-20), recorded before analysis
- Two pilot studies (orders 68 and 132) came up again in the random order. They were coded
  afresh with the final sheet and count like any other sampled study; the pilot sheet is not
  used for them.
- Two Copernicus records (orders 89 and 141) are hosted on journal sites the survey's network
  could not reach (gmd.copernicus.org, asr.copernicus.org). They are logged as E5.
- The 60th inclusion was reached at order 144; records after it were not screened.

## Amendment 3 (2026-12-21): who codes, recorded before the second coding
- The study has a single author, so there is no co-author to act as second coder.
- **First coding:** the 60 included studies were coded with an AI assistant (Claude, Anthropic)
  working from the full texts. Every value is backed by a quoted passage in the `evidence`
  column. The manuscript states this.
- **Second coding:** the author codes the 12-study reliability sample (`reliability_sample.csv`,
  seed 20261221) blind, from the papers themselves, without seeing `coding.csv` or the
  survey results and without AI help, following `SECOND_CODER_GUIDE.md`. The check therefore
  measures agreement between the AI-assisted first coding and an independent human coding.
- Agreement is computed by `reliability.py`:
  - Cohen's kappa for C5, C6 (not reported vs reported) and C9, as planned;
  - percent agreement for C5 to C9, reported next to kappa.
- To keep the check short, the second coder codes C5 to C9 only (the items behind the
  survey's main results), finding the passages by keyword search as set out in the guide.
  Data type and time step are not double-coded.
- In the first coding, C9 is "no" for all 12 sampled studies. If the second coder agrees,
  kappa for C9 is undefined; if not, it can be near zero despite high agreement. Percent
  agreement is the main figure for C9.
- Disagreements are resolved against the paper's text, and the resolved values are used.
  Where a disagreement shows that a decision rule was applied unevenly, the rule is
  re-applied to all 60 studies and the changes are listed. The kappa values reported are
  those from before resolution.

## Amendment 4 (2026-12-25): blind AI re-coding in place of a human second coder, recorded before it was run
- The author could not code the 12-study sample. A blind human second coding (Amendment 3)
  was therefore not done, and the manuscript says so.
- In its place, a second AI coding run codes C5 to C9 for the same 12 studies
  (`reliability_sample.csv`, seed 20261221):
  - It is done by a new AI agent (Claude, Anthropic) started without the conversation in which
    the first coding was done.
  - The agent is given only a folder holding the 12 full texts as plain text, the C5 to C9
    decision rules from `SECOND_CODER_GUIDE.md` and an empty sheet. It is told not to read
    any other file or use the web.
  - The agent works in the same container as the repository, so this is an instruction and
    is not technically enforced.
  - Every value must be backed by a verbatim quote from the text.
- The result is reported as consistency between two independent AI coding runs, **not** as
  inter-rater reliability between people.
  - Kappa and percent agreement are computed by `reliability.py`, as in Amendment 3.
  - Output files: `reliability_ai_rerun.csv` and `reliability_ai_rerun_results.md`.
- Quotes from both runs are checked automatically against the full texts. The author checks
  by hand that the quotes for at least 4 of the 12 studies appear in the published papers.
- Disagreements are resolved against the paper's text, the resolved values are used, and
  any rule that turns out to have been applied unevenly is re-applied to all 60 studies.
