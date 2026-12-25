"""Decomposition of the D4/D5 protocol difference at a one-day window (W = 144).

literature_window144.csv (run_literature_datasets.py) gives the total
difference at W = 144. This script splits it, as Table 3 does at W = 60, into
the input effect (B - A), the training effect (C - B in the paper, column
bias_training) and the scoring bias (D - C in the paper, column
bias_composition), using run_artifact_decompose.run with the W = 144 feature
builders and split of run_window_depth.py. Output:
literature_window144_decomposition.csv. Run time: a few minutes per record.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_pipeline as FP                                   # noqa: E402
import run_artifact_aligned as RA                             # noqa: E402
import run_artifact_decompose as RD                           # noqa: E402
import run_window_depth as WD                                 # noqa: E402

W = 144
STEP = pd.Timedelta('10min')
SEQ_LEN, HORIZONS = 36, (1, 3, 6)
RECORDS = (('D4', 'D4 SDWPF turbine 24'), ('D5', 'D5 Turkey SCADA T1'))
OUT_CSV = os.path.join(HERE, 'literature_window144_decomposition.csv')


def main():
    FP.build_features_segmented = lambda s, step: WD.build_segmented(s, step, W)
    FP.naive_features = lambda s: WD.build_naive(s, W)
    RA.gap_aware_split = WD.make_split(W)
    RD.gap_aware_split = RA.gap_aware_split
    rows = []
    for key, name in RECORDS:
        for interp in (True, False):
            try:
                s = RA.load_dataset(key, interpolate=interp)
            except FileNotFoundError:
                continue
            RD.run(name + ('' if interp else ' [no filling]'), s, STEP, SEQ_LEN,
                   HORIZONS, rows)
    df = pd.DataFrame(rows)
    df['W'] = W
    df.to_csv(OUT_CSV, index=False)
    print(df[['dataset', 'horizon', 'model', 'skill_A', 'skill_C', 'bias_feature',
              'bias_training', 'bias_composition', 'bias_total']].to_string(index=False))


if __name__ == '__main__':
    main()
