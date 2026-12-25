# Survey results: how wind forecasting studies handle and report missing data

Status 2026-12-25: sample complete (60 studies). Studies were coded in a model-assisted
coding run (a large language model; tool named in PROTOCOL.md, Amendment 3) against a fixed
codebook, each value linked to a verbatim quote. A second, independent coding run checked
12 studies; the results below use the values after its disagreements were resolved
(`reliability_resolution.md`).

## Sample

- Population: 2,510 OpenAlex records (`population.csv`); open-access frame: 870 (`frame.csv`).
- Screened in random order (seed 20261220) until 60 studies were included: 144 records.
  - 60 included.
  - 33 excluded on title and abstract: E3 not wind forecasting (30), E1 review (2), E4 (1).
  - 16 excluded at full text: E5 Elsevier API refused (9), E5 link broken or host unreachable (4),
    E4 time step over 1 h (3).
  - 35 Elsevier records skipped and logged E5 (Amendment 2).
- Included studies by publisher: MDPI 44, Frontiers 8, IEEE 5, Elsevier journals via open copies 3.
- Data: 56 of 60 use measured data (SCADA, met masts, wind farm or grid operator series);
  one each uses reanalysis, simulated data, a benchmark set and an unstated source.

The sample is drawn from open-access papers, so it over-represents MDPI (24 % of the
open-access population, 43 % of the frame, 73 % of the sample) and has few Elsevier papers. See Limitations.

## Main results (n = 60; 95 % Wilson intervals)

| Item | Studies | Share (95 % CI) |
|---|---|---|
| Mention missing data at all (C5) | 24 | 40 % (29–53 %) |
| Report how much data is missing or removed (C7) | 3 | 5 % (2–14 %) |
| Report gap structure: lengths, timing, longest gap (C8) | 0 | 0 % (0–6 %) |
| Fully reported (C5, C7 and C8 all yes) | 0 | 0 % (0–6 %) |
| Include a persistence baseline (C9) | 14 | 23 % (14–35 %) |
| Report skill relative to persistence (C10) | 12 | 20 % (12–32 %) |
| Data public (C2) | 21 | 35 % (24–48 %) |
| Code public (C12) | 2 | 3 % (1–11 %) |
| **Exposed** to the gap-ignoring shortcut (protocol definition) | 40 | 67 % (54–77 %) |

*Exposed* = measured data, missing values deleted or handling not reported, and lagged or
windowed inputs (PROTOCOL.md, Coding).

### How missing data are handled (C6)

| Handling | Studies |
|---|---|
| Not reported | 32 |
| Filled (linear, Newton or Lagrange interpolation, forward fill, imputation) | 12 |
| Deleted (rows, days or outliers removed) | 9 |
| Gap-free segment or period selected | 3 |
| Gap-aware: gaps kept out of windows or scoring | 2 |
| Other (value correction only, handling unspecified) | 2 |

Only 2 studies keep gaps out of the forecast windows or the scores: one discards windows
that contain missing data, and one excludes missing and abnormal values from scoring (following
the SDWPF rule).

### Implied missingness

Where period, time step and record count are all stated, the expected count was checked.
Most such series are complete (for example 8,760 hourly values for one year). In one study,
35,037 of 35,040 expected 15-minute values are present: 3 are missing and not mentioned.
Several studies give a record count without a period, so the check is impossible.
Two studies use the public Turkish SCADA set on Kaggle, which has missing timestamps; one
says missing values were "handled" without saying how, and the other does not mention them.

## What this means for the paper

- Missing data are mentioned by fewer than half of studies, quantified by 5 %, and
  described by gap structure in none. A reader cannot tell from almost any paper whether its
  lagged inputs span gaps.
- Two in three studies are exposed to the shortcut the paper measures (deleting rows, then
  building lags by counting rows), and only 2 in 60 evaluate in a gap-aware way.
- Fewer than one in four compare against persistence, which is the baseline the paper uses to
  judge skill.

## Limitations

- Open-access frame only: MDPI-heavy, and Elsevier, Springer, Wiley and Nature papers are
  missing (Amendments 1 and 2). If subscription journals report missing data better, these
  shares overstate the problem for the field as a whole.
- Reliability is the agreement between two independent model-based coding runs on 12
  studies: 57 of 60 values agree (C5 kappa 0.82, C6 1.00, C9 92 % agreement), and every
  quote was matched to the full texts (for 4 studies, also checked by the author against the
  published papers). The three disagreements were resolved against the text, and the rules behind them re-applied to all 60 studies (`reliability_resolution.md`).
- Coding is based on what the paper states; a study may handle gaps well and not say so.
  The survey measures reporting, not the actual practice.

## Pilot (reported separately, not part of the results)

11 studies, coded with the draft sheet: 4 mention missing data, 2 report the amount,
0 report gap structure, and 2 use persistence (`pilot_coding.csv`).
