"""Does the bias survive better forecasting models?

Table 3 uses one XGBoost configuration that predicts the wind speed level and
is, on most records, no better than persistence. This script repeats arms A
(gap-aware) and C (gap-ignoring, calendar-aligned) with two models that
predict the CHANGE from the current value (target y[t+H] - y[t], forecast =
y[t] + model output), a standard way to make a model beat persistence at
short horizons:

  XGB-change    XGBoost, max_depth and min_child_weight tuned
  Ridge-change  ridge regression on standardised features, alpha tuned

Tuning (as in run_robustness.py): settings are chosen on a chronological
validation block at the end of the gap-aware training set (last 20 %, after
an embargo of seq_len + H rows), by validation RMSE, and then applied
unchanged to BOTH arms, so tuning cannot favour either protocol. The test
window is never used for any choice.

Features, splits, horizons and the block bootstrap are those of Table 3
(run_artifact_aligned.py). Every record present is run (D1-D3 as in the
paper, D4/D5 from run_literature_datasets.py). Output: stronger_models.csv.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_pipeline as FP                                   # noqa: E402
import run_artifact_aligned as RA                             # noqa: E402
from config import SEED, xgb_params                           # noqa: E402

N_BOOT = int(os.environ.get('SM_NBOOT', 1000))
VAL_FRAC = 0.2
OUT_CSV = os.path.join(HERE, 'stronger_models.csv')

GRIDS = {
    'XGB-change': [dict(max_depth=d, min_child_weight=w)
                   for d, w in itertools.product((1, 2, 4, 6), (1, 20, 100, 300, 1000))],
    'Ridge-change': [dict(alpha=a) for a in (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)],
}
RECORDS = list(RA.DATASETS) + [
    ('D4 SDWPF turbine 24', pd.Timedelta('10min'), 36, (1, 3, 6)),
    ('D5 Turkey SCADA T1', pd.Timedelta('10min'), 36, (1, 3, 6)),
]


def make(model, p):
    if model == 'XGB-change':
        return XGBRegressor(**xgb_params(n_jobs=4, n_estimators=600,
                                         learning_rate=0.03, **p))
    return make_pipeline(StandardScaler(), Ridge(alpha=p['alpha']))


def fit_predict_change(model, p, Xtr, ytr, now_tr, Xte, now_te):
    """Fit on the change y - y_now, return level forecasts y_now + change."""
    m = make(model, p)
    m.fit(Xtr, ytr - now_tr)
    return now_te + m.predict(Xte)


def tune(model, series, fgap, gcols, tr, H, seq_len):
    cut = int(len(tr) * (1 - VAL_FRAC))
    fit_rows, val_rows = tr[:cut], tr[cut + seq_len + H:]
    X = lambda r: fgap.iloc[r][gcols].values
    now = lambda r: fgap.iloc[r]['lag_0'].values
    best, best_r = None, np.inf
    for p in GRIDS[model]:
        pred = fit_predict_change(model, p, X(fit_rows),
                                  series.values[fit_rows + H], now(fit_rows),
                                  X(val_rows), now(val_rows))
        r = float(np.sqrt(np.mean((series.values[val_rows + H] - pred) ** 2)))
        if r < best_r:
            best, best_r = p, r
    return best


def run(name, series, step, seq_len, horizons, out):
    print(f"\n{'=' * 78}\n  {name}\n{'=' * 78}", flush=True)
    seg = pd.Series(FP.segment_ids(series.index, step), index=series.index)
    fgap = FP.build_features_segmented(series, step)
    gcols = [c for c in fgap.columns if c != '_seg']
    fnav = FP.naive_features(series)
    for H in horizons:
        sp = RA.gap_aware_split(series, fgap, H, seq_len)
        if sp is None:
            continue
        _, tr, te = sp
        tr2, te2, fc = RA.naive_aligned_split(series, H, tr, te, fnav)
        y_a, now_a = series.values[te + H], fgap.iloc[te]['lag_0'].values
        y_c, now_c = te2['target'].values, te2['lag_0'].values
        for model in GRIDS:
            p = tune(model, series, fgap, gcols, tr, H, seq_len)
            pa = fit_predict_change(model, p, fgap.iloc[tr][gcols].values,
                                    series.values[tr + H],
                                    fgap.iloc[tr]['lag_0'].values,
                                    fgap.iloc[te][gcols].values, now_a)
            pc = fit_predict_change(model, p, tr2[fc].values,
                                    tr2['target'].values,
                                    tr2['lag_0'].values, te2[fc].values,
                                    now_c)
            ea, ep_a = y_a - pa, y_a - now_a
            ec, ep_c = y_c - pc, y_c - now_c
            sk_a, sk_c = RA.skill_from_err(ea, ep_a), RA.skill_from_err(ec, ep_c)
            _, p_a = FP.diebold_mariano(ea, ep_a, h=H)
            lo, hi = RA.bias_ci(ea, ep_a, series.index[te], ec, ep_c,
                                te2.index, seg, n_boot=N_BOOT,
                                block=RA.BLOCK, seed=SEED)
            row = dict(dataset=name, horizon=H, model=model, params=str(p),
                       skill_A=round(sk_a, 2), skill_C=round(sk_c, 2),
                       dm_p_A=float(f'{p_a:.3g}'), bias=round(sk_c - sk_a, 2),
                       bias_ci_low=round(lo, 2), bias_ci_high=round(hi, 2),
                       ratio_C_over_A=(round(sk_c / sk_a, 2)
                                       if sk_a > 0 else np.nan),
                       f=round(1 - len(te) / len(te2), 3),
                       n_test_A=len(te), n_test_C=len(te2))
            out.append(row)
            print(f"  H={H:>2} {model:<13} {str(p):<40} A {sk_a:+6.2f} "
                  f"(DM p={p_a:.3f})  C {sk_c:+6.2f}  bias {sk_c - sk_a:+5.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}]", flush=True)


if __name__ == '__main__':
    out = []
    for name, step, seq_len, horizons in RECORDS:
        try:
            s = RA.load_dataset(name[:2])
        except FileNotFoundError as e:
            print(f'[skip {name[:2]}]', e)
            continue
        run(name, s, step, seq_len, horizons, out)
    df = pd.DataFrame(out)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {OUT_CSV}')
    print(df.drop(columns=['params']).to_string(index=False))
