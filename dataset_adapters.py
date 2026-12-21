import glob
import os
import numpy as np
import pandas as pd

def fill_short_gaps(s, limit):
    """Linearly fill ONLY runs of at most `limit` consecutive NaNs that have a
    valid value on both sides. Longer gaps are left untouched (pandas'
    interpolate(limit=N) would also fill the first N samples of every longer
    gap, using a value from after the gap). Returns (series, n_filled)."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform('sum')
    inside = s.interpolate(limit_area='inside')
    mask = isna & (run_len <= limit) & inside.notna()
    out = s.copy()
    out[mask] = inside[mask]
    return out, int(mask.sum())


# Adapter 1 — ZephIR 300 (CSV, ~17-s profile scans -> resample to chosen grid)
def load_zephir(folder, height_m=38, resample='1min', interpolate=True):
    """ZephIR 300 CSV files. Heights: 14,38,63,72,94,119,145,156,179,199,249."""
    files = sorted(set(glob.glob(os.path.join(
        folder, 'ZephIR_windlidar_*.[Cc][Ss][Vv]'))))
    if not files:
        raise FileNotFoundError(f"No ZephIR CSVs in {folder}")

    col = f'Horizontal Wind Speed (m/s) at {height_m}m'
    frames = []
    for f in files:
        d = pd.read_csv(f, skiprows=1, usecols=['Time and Date', col],
                        na_values=['#N/A', '9999', ''])
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    raw['dt'] = pd.to_datetime(raw['Time and Date'],
                               format='%d/%m/%Y %H:%M:%S')
    s = pd.to_numeric(raw.set_index('dt')[col], errors='coerce')
    s = s.where(s.between(0, 45))                       # physical QC
    s = s.resample(resample).mean()
    n_filled = 0
    if interpolate:
        s, n_filled = fill_short_gaps(s, limit=5)
    s = s.dropna()
    s.name = 'wind_speed'
    meta = dict(name='ZephIR300', height_m=height_m, resolution=resample,
                site='North Sea', license='provided', n_filled=n_filled,
                notes='~17-s profile scans averaged to grid')
    return s, meta

# Adapter 2 — WFIP3 DOE Buoy 130 lidar (netCDF, native 10-minute)
def load_wfip3_buoy(folder, height_m=38, resample='10min', interpolate=True):
    """WFIP3 DOE Buoy 130 lidar netCDF (.nc). Heights:
    10,38,57,87,107,137,157,177,197,247,277. Native 10-min, QC flags 0/1."""
    import xarray as xr
    files = sorted(glob.glob(os.path.join(folder, '*.nc')))
    if not files:
        raise FileNotFoundError(f"No .nc files in {folder}")

    parts, heights = [], set()
    for f in files:
        with xr.open_dataset(f) as ds:
            h = ds['height'].values
            j = int(np.argmin(np.abs(h - height_m)))     # nearest height
            actual_h = float(h[j])
            if abs(actual_h - height_m) > 2:
                raise ValueError(f"{os.path.basename(f)}: nearest height "
                                 f"{actual_h} m, requested {height_m} m")
            heights.add(actual_h)
            hws = ds['horizontal_wind_speed'].isel(height=j).values
            qc = ds['qc_horizontal_wind_speed'].isel(height=j).values
            hws = np.where(qc == 0, hws, np.nan)         # keep only good QC
            parts.append(pd.Series(hws,
                                   index=pd.to_datetime(ds['time'].values)))

    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep='first')]            # de-dup overlaps
    s = s.where(s.between(0, 45))
    # regular grid at native resolution; short gaps (<=30 min) interpolated
    s = s.resample(resample).mean()
    n_filled = 0
    if interpolate:
        s, n_filled = fill_short_gaps(s, limit=3)
    s = s.dropna()
    s.name = 'wind_speed'
    actual_h = sorted(heights)[0] if len(heights) == 1 else sorted(heights)
    meta = dict(name='WFIP3_Buoy130', height_m=actual_h, resolution=resample,
                n_filled=n_filled,
                site='Martha\'s Vineyard (offshore)', license='public domain',
                notes='native 10-min, QC-filtered (qc==0 only)')
    return s, meta

# Adapter 3 — SDWPF (Baidu KDD Cup 2022), one turbine's nacelle wind speed
SDWPF_FILE = 'sdwpf_245days_v1.csv'
SDWPF_START = '2020-01-01'   # the KDD file has day numbers, not dates


def _sdwpf_table(folder):
    path = os.path.join(folder, SDWPF_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (see data/README.md)")
    d = pd.read_csv(path, usecols=['TurbID', 'Day', 'Tmstamp', 'Wspd',
                                   'Wdir', 'Ndir'])
    d['dt'] = (pd.Timestamp(SDWPF_START) + pd.to_timedelta(d['Day'] - 1, 'D')
               + pd.to_timedelta(d['Tmstamp'] + ':00'))
    # invalid: missing, outside 0-45 m/s, or a record the dataset authors
    # define as abnormal through its direction channels (Zhou et al. 2022)
    bad = (d['Wspd'].isna() | ~d['Wspd'].between(0, 45)
           | ~d['Wdir'].between(-180, 180) | ~d['Ndir'].between(-720, 720))
    d['Wspd'] = d['Wspd'].where(~bad)
    return d


def sdwpf_median_turbine(folder):
    """Turbine whose share of invalid wind speeds is the median of the 134
    (lower median; ties broken by turbine id). Fixed before any model run."""
    d = _sdwpf_table(folder)
    share = d.groupby('TurbID')['Wspd'].apply(lambda x: x.isna().mean())
    order = share.reset_index().sort_values(['Wspd', 'TurbID'])
    return int(order.iloc[(len(order) - 1) // 2]['TurbID'])


def load_sdwpf(folder, turbine=None, interpolate=True, table=None):
    """SDWPF 245-day KDD Cup file (figshare 10.6084/m9.figshare.24798654.v2),
    native 10-min. Short gaps (<= 30 min) filled as for D2."""
    d = _sdwpf_table(folder) if table is None else table
    if turbine is None:
        turbine = sdwpf_median_turbine(folder)
    s = d.loc[d['TurbID'] == turbine].set_index('dt')['Wspd'].sort_index()
    s = s[~s.index.duplicated(keep='first')].resample('10min').mean()
    n_filled = 0
    if interpolate:
        s, n_filled = fill_short_gaps(s, limit=3)
    s = s.dropna()
    s.name = 'wind_speed'
    meta = dict(name=f'SDWPF_T{turbine}', height_m='hub', resolution='10min',
                n_filled=n_filled, site='Longyuan wind farm, China',
                license='see figshare record',
                notes='KDD Cup 2022 file; synthetic calendar from day numbers')
    return s, meta


# Adapter 4 — Turkish wind turbine SCADA (Kaggle, Erisen 2018), T1.csv
def load_turkey_scada(folder, interpolate=True):
    """One turbine, 2018, 10-min. Missing timestamps are the gaps.
    Short gaps (<= 30 min) filled as for D2."""
    path = os.path.join(folder, 'T1.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (see data/README.md)")
    d = pd.read_csv(path, encoding='utf-8-sig')
    d['dt'] = pd.to_datetime(d['Date/Time'], format='%d %m %Y %H:%M')
    s = d.set_index('dt')['Wind Speed (m/s)'].sort_index()
    s = s[~s.index.duplicated(keep='first')].where(lambda x: x.between(0, 45))
    s = s.resample('10min').mean()
    n_filled = 0
    if interpolate:
        s, n_filled = fill_short_gaps(s, limit=3)
    s = s.dropna()
    s.name = 'wind_speed'
    meta = dict(name='Turkey_SCADA_T1', height_m='hub', resolution='10min',
                n_filled=n_filled, site='Turkey (onshore)',
                license='see Kaggle record', notes='Kaggle wind turbine SCADA')
    return s, meta


# Registry — pipeline calls these by name
ADAPTERS = {
    'zephir': load_zephir,
    'wfip3_buoy': load_wfip3_buoy,
    'sdwpf': load_sdwpf,
    'turkey_scada': load_turkey_scada,
}


if __name__ == '__main__':
    # Self-test on the buoy files next to this script
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'buoy_data')
    s, meta = load_wfip3_buoy(test_dir, height_m=38)
    print("META:", meta)
    print("Samples:", len(s))
    print("Range :", f"{s.min():.2f}-{s.max():.2f} m/s")
    print("Mean  :", f"{s.mean():.2f} +- {s.std():.2f}")
    print("Index contiguous:",
          (s.index.to_series().diff().dropna()
           == pd.Timedelta(meta['resolution'])).all())
    print("First 3:\n", s.head(3))
