import numpy as np, pandas as pd, hashlib
def fit_numeric_stats(df, numeric_cols):
    stats = {}
    for c in numeric_cols:
        col = df[c].astype("float64"); m = float(col.mean()); s = float(col.std() + 1e-8); stats[c] = (m, s)
    return stats
def apply_numeric_stats(df, numeric_cols, stats):
    arrs = []
    for c in numeric_cols:
        x = df[c].astype("float64").fillna(stats[c][0]).to_numpy(); z = (x - stats[c][0]) / stats[c][1]; arrs.append(z)
    if len(arrs) == 0: return np.zeros((len(df), 0), dtype="float32")
    return np.stack(arrs, axis=1)
class HashedCategoricalMapper:
    def __init__(self, cols, buckets=64, seed=1337): self.cols = list(cols); self.buckets = int(buckets); self.seed = int(seed)
    def _hash(self, val, colname):
        s = f"{colname}::{val}::{self.seed}"; h = hashlib.sha1(s.encode("utf-8")).hexdigest(); return int(h[:8], 16) % self.buckets
    def transform_col(self, series: pd.Series):
        if len(self.cols) == 0: return np.zeros((len(series),), dtype="int64")
        return series.astype(str).fillna("NA").map(lambda v: self._hash(v, series.name)).to_numpy(dtype="int64")
