"""Imputation versus deletion: how does filling the gaps change the skill?

Many studies fill gaps instead of deleting rows (12 of 60 in the literature
survey, survey/summary.md). This script compares, on the calendar window of
Table 3:

  A  gap-aware reference (observed data only, run_artifact_aligned.py)
  C  deletion: gap-ignoring rows (Table 3)
  I  imputation: every remaining gap is filled on the regular grid, features
     and model are built on the filled series (now contiguous), trained on
     the training period and scored three ways:
       I_all  every origin in the test window, filled targets included
              (what a study that imputes and then scores everything reports)
       I_obs  only origins whose target was observed
       I_A    exactly A's test rows (isolates training on filled data)
     I_all - A is split, as the paper splits deletion, into a training
     effect (I_A - A: the same rows, a model trained on filled data; a real
     change in model quality, not an evaluation error) and a scoring effect
     (I_all - I_A: the same model, scored on extra rows).

Fill methods: 'linear' (time interpolation across the gap) and 'ffill'
(last observation carried forward), the two most common in the survey.
Values the loader already filled (short gaps, as in Table 3) count as
observed, exactly as in arm A. On A's rows the filled-series features equal
A's features except the Kalman filter, which runs through the filled gaps
instead of restarting at each segment.
Under forward fill, persistence is exact on a target inside a filled stretch,
so skill on filled targets is not defined; their RMSEs are reported instead.

The bootstrap for I_all - A uses run_artifact_aligned.bias_ci with segment
ids on the full grid. Models: the paper's XGBoost and ridge (as in the
decomposition). Output: imputation_comparison.csv.
"""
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
from config import SEED                                       # noqa: E402

N_BOOT = int(os.environ.get('IMP_NBOOT', 1000))
OUT_CSV = os.path.join(HERE, 'imputation_comparison.csv')
METHODS = ('linear', 'ffill')
MODELS = ('XGBoost', 'Ridge')
RECORDS = list(RA.DATASETS[1:]) + [            # D1 has no gaps to fill
    ('D4 SDWPF turbine 24', pd.Timedelta('10min'), 36, (1, 3, 6)),
    ('D5 Turkey SCADA T1', pd.Timedelta('10min'), 36, (1, 3, 6)),
]


def make(model):
    if model == 'XGBoost':
        return XGBRegressor(**RA.XGB)
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def impute(series, step, method):
    """Return (filled series on the full grid, boolean 'observed' mask)."""
    grid = pd.date_range(series.index[0], series.index[-1], freq=step)
    s = series.reindex(grid)
    observed = s.notna()
    if method == 'linear':
        s = s.interpolate(method='time')
    elif method == 'ffill':
        s = s.ffill()
    else:
        raise ValueError(method)
    s.name = series.name
    return s, observed


def grid_segments(series, grid, step):
    """Segment id on the full grid: observed segments keep their id, filled
    stretches take the id of the segment after them (blocks never cross from
    one observed segment into the next)."""
    seg = pd.Series(FP.segment_ids(series.index, step), index=series.index)
    return seg.reindex(grid).bfill().astype(int)


def skill(y, p, n):
    return RA.skill_from_err(y - p, y - n)


def run(name, series, step, seq_len, horizons, out):
    print(f"\n{'=' * 78}\n  {name}\n{'=' * 78}", flush=True)
    fgap = FP.build_features_segmented(series, step)
    gcols = [c for c in fgap.columns if c != '_seg']
    fnav = FP.naive_features(series)
    filled = {m: impute(series, step, m) for m in METHODS}
    grid = filled['linear'][0].index
    seg_grid = grid_segments(series, grid, step)
    share = 100 * (1 - filled['linear'][1].mean())
    print(f"  filled share of the grid: {share:.2f}%")
    feats = {m: FP.build_features_segmented(filled[m][0], step)
             for m in METHODS}

    for H in horizons:
        sp = RA.gap_aware_split(series, fgap, H, seq_len)
        if sp is None:
            continue
        _, tr, te = sp
        t_start, t_end = series.index[te[0]], series.index[te[-1]]
        train_end = series.index[tr[-1]]
        y_a, now_a = series.values[te + H], fgap.iloc[te]['lag_0'].values
        tr2, te2, fc = RA.naive_aligned_split(series, H, tr, te, fnav)
        a_idx = series.index[te]

        for model in MODELS:
            m = make(model)
            m.fit(fgap.iloc[tr][gcols].values, series.values[tr + H])
            ea = y_a - m.predict(fgap.iloc[te][gcols].values)
            epa = y_a - now_a
            sk_a = RA.skill_from_err(ea, epa)

            m = make(model)
            m.fit(tr2[fc].values, tr2['target'].values)
            yc = te2['target'].values
            sk_c = skill(yc, m.predict(te2[fc].values), te2['lag_0'].values)

            for meth in METHODS:
                s_f, obs = filled[meth]
                dn = FP.naive_frame(s_f, H, feats[meth][gcols])
                itr, ite = FP.naive_calendar_split(dn, train_end, t_start,
                                                   t_end)
                mi = make(model)
                mi.fit(itr[gcols].values, itr['target'].values)
                pred = pd.Series(mi.predict(ite[gcols].values), index=ite.index)
                y_i, n_i = ite['target'].values, ite['lag_0'].values
                ei_all = y_i - pred.values
                sk_all = RA.skill_from_err(ei_all, y_i - n_i)
                tgt_obs = obs.reindex(ite['_target_ts']).to_numpy()
                sk_obs = skill(y_i[tgt_obs], pred.values[tgt_obs],
                               n_i[tgt_obs])
                pa = pred.reindex(a_idx).values
                sk_ia = skill(y_a, pa, now_a)
                fil = ~tgt_obs                     # targets that were filled
                rm = lambda e: float(np.sqrt(np.mean(e ** 2))) if e.size else np.nan
                rmse_fil_m = rm(y_i[fil] - pred.values[fil])
                rmse_fil_p = rm(y_i[fil] - n_i[fil])   # 0 under ffill inside a gap
                lo, hi = RA.bias_ci(ea, epa, a_idx, ei_all, y_i - n_i,
                                    ite.index, seg_grid, n_boot=N_BOOT,
                                    block=RA.BLOCK, seed=SEED)
                row = dict(dataset=name, horizon=H, model=model, fill=meth,
                           filled_pct=round(share, 2),
                           skill_A=round(sk_a, 2), skill_C=round(sk_c, 2),
                           skill_I_all=round(sk_all, 2),
                           skill_I_obs=round(sk_obs, 2),
                           skill_I_A=round(sk_ia, 2),
                           n_filled_targets=int(fil.sum()),
                           rmse_model_filled=round(rmse_fil_m, 4),
                           rmse_pers_filled=round(rmse_fil_p, 4),
                           bias_deletion=round(sk_c - sk_a, 2),
                           bias_imputation=round(sk_all - sk_a, 2),
                           imp_training=round(sk_ia - sk_a, 2),
                           imp_scoring=round(sk_all - sk_ia, 2),
                           bias_imp_ci_low=round(lo, 2),
                           bias_imp_ci_high=round(hi, 2),
                           n_A=len(te), n_C=len(te2), n_I_all=len(ite),
                           n_I_obs=int(tgt_obs.sum()))
                out.append(row)
                print(f"  H={H:>2} {model:<7} {meth:<6} A {sk_a:+6.2f}  "
                      f"C {sk_c:+6.2f}  I_all {sk_all:+6.2f} "
                      f"[bias {sk_all - sk_a:+.2f} ({lo:+.2f}, {hi:+.2f})]  "
                      f"I_obs {sk_obs:+6.2f}  I_A {sk_ia:+6.2f}", flush=True)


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
    print(df.to_string(index=False))
