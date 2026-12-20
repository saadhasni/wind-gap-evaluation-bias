"""Table 3 and the decomposition repeated on two public records that the
surveyed studies use (survey/summary.md):

  D4  SDWPF (Baidu KDD Cup 2022), turbine with the median share of invalid
      wind speeds (turbine 24), 245 days at 10 min
  D5  Turkish wind turbine SCADA (Kaggle, T1.csv), 2018 at 10 min

Same settings as D2/D3 (step 10 min, lags up to 60, embargo 36, horizons 1, 3, 6; gaps of up
to 30 min filled). Also run without any filling as a sensitivity check.
A second pass uses a one-day input window (W = 144 steps), the input length
of the official SDWPF baseline (PaddlePaddle/PGL, KDD Cup 2022 config), with
the window-depth machinery of run_window_depth.py.
Writes its own CSVs so the D1-D3 tables are left untouched:
  literature_aligned.csv, literature_decomposition.csv, literature_records.csv,
  literature_window144.csv, literature_mixture.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_pipeline as FP                                   # noqa: E402
import run_artifact_aligned as RA                             # noqa: E402
import run_artifact_decompose as RD                           # noqa: E402

STEP = pd.Timedelta('10min')
SEQ_LEN, HORIZONS = 36, (1, 3, 6)
RECORDS = (('D4', 'D4 SDWPF turbine 24'), ('D5', 'D5 Turkey SCADA T1'))


def record_stats(name, s, filled):
    span = int((s.index[-1] - s.index[0]) / STEP) + 1
    seg = FP.segment_ids(s.index, STEP)
    gaps = s.index.to_series().diff().dropna() / STEP - 1
    gaps = gaps[gaps > 0]
    return dict(dataset=name, gaps_filled_30min=filled, start=str(s.index[0]),
                end=str(s.index[-1]), grid_steps=span, rows=len(s),
                missing_pct=round(100 * (1 - len(s) / span), 2),
                segments=int(seg.max() + 1),
                median_gap_steps=float(gaps.median()) if len(gaps) else 0,
                longest_gap_steps=int(gaps.max()) if len(gaps) else 0)


def main():
    aligned, decomp, stats = [], [], []
    for interp in (True, False):
        tag = '' if interp else ' [no filling]'
        for key, name in RECORDS:
            try:
                s = RA.load_dataset(key, interpolate=interp)
            except FileNotFoundError as e:
                print(f'[skip {key}]', e)
                continue
            stats.append(record_stats(name + tag, s, interp))
            RA.run(name + tag, s, STEP, SEQ_LEN, HORIZONS, aligned)
            RD.run(name + tag, s, STEP, SEQ_LEN, HORIZONS, decomp)
    if not aligned:
        print('No results.')
        return
    pd.DataFrame(stats).to_csv(os.path.join(HERE, 'literature_records.csv'),
                               index=False)
    da = pd.DataFrame(aligned)
    da.to_csv(os.path.join(HERE, 'literature_aligned.csv'), index=False)
    dd = pd.DataFrame(decomp)
    dd.to_csv(os.path.join(HERE, 'literature_decomposition.csv'), index=False)
    import mixture_check as MC                     # exposure f and Eq. (2)
    mt = MC.analyse(dd, da)
    mt['dataset'] = dd['dataset'].values
    mt.to_csv(os.path.join(HERE, 'literature_mixture.csv'), index=False)
    print(mt.to_string(index=False))
    print(pd.DataFrame(stats).to_string(index=False))
    print(da[['dataset', 'horizon', 'skill_honest', 'skill_naive',
              'bias_total', 'bias_ci_low', 'bias_ci_high',
              'row_expansion']].to_string(index=False))
    print(dd[['dataset', 'horizon', 'model', 'skill_A', 'skill_B', 'skill_D',
              'skill_C', 'bias_training', 'bias_composition',
              'bias_total']].to_string(index=False))


def window_pass(W=144):
    """Table 3 arms at input window W (lags up to W). Patches the feature
    builders, so it runs after main()."""
    import run_window_depth as WD
    rows = []
    FP.build_features_segmented = lambda s, step: WD.build_segmented(s, step, W)
    FP.naive_features = lambda s: WD.build_naive(s, W)
    RA.gap_aware_split = WD.make_split(W)
    for interp in (True, False):
        tag = '' if interp else ' [no filling]'
        for key, name in RECORDS:
            try:
                s = RA.load_dataset(key, interpolate=interp)
            except FileNotFoundError:
                continue
            out = []
            RA.run(f'{name}{tag}', s, STEP, SEQ_LEN, HORIZONS, out)
            for r in out:
                r['W'] = W
                r['f'] = round(1 - r['n_test_honest'] / r['n_test_naive'], 3)
            rows += out
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, f'literature_window{W}.csv'), index=False)
    print(df[['dataset', 'W', 'horizon', 'f', 'skill_honest', 'skill_naive',
              'bias_total', 'bias_ci_low', 'bias_ci_high']].to_string(index=False))


if __name__ == '__main__':
    main()
    window_pass(144)
