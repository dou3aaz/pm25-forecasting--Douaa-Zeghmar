import os
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import GroupKFold, KFold

SEED = 42
TEST_CUTOFF = pd.Timestamp("2025-01-01")
MIN_OBS_THRESHOLD = 30

META_COLS = [
    "date", "datetime_utc", "id", "latitude", "longitude",
    "pm25", "sensor_name", "year", "month", "season"
]
S5P_INDICATOR_COLS = ["NO2", "CO", "O3"]


def build_temporal_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Build strictly past-only temporal features per GEE station id on a regular daily grid."""
    df_in = df_in.copy()
    df_in["date"] = pd.to_datetime(df_in["date"])
    out_frames = []

    for gid, grp in df_in.groupby("id", sort=False):
        grp = grp.sort_values("date").copy()
        full_dates = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        grid = grp.set_index("date").reindex(full_dates)
        grid.index.name = "date"
        grid["id"] = gid
        grid["is_observed"] = grid["pm25"].notna()

        for lag in [1, 2, 3]:
            grid[f"pm25_lag{lag}"] = grid["pm25"].shift(lag)
            grid[f"AOD_lag{lag}"] = grid["AOD"].shift(lag)
        for col in ["NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]:
            grid[f"{col}_lag1"] = grid[col].shift(1)

        for col in ["AOD", "temperature_celsius", "NO2", "pressure_mb"]:
            grid[f"{col}_diff1"] = grid[col] - grid[col].shift(1)
        grid["AOD_roc_3d"] = (grid["AOD"] - grid["AOD"].shift(3)) / 3.0
        grid["pm25_diff_lag1_lag2"] = grid["pm25"].shift(1) - grid["pm25"].shift(2)

        for win in [3, 7]:
            grid[f"pm25_roll_mean_{win}d"] = grid["pm25"].shift(1).rolling(win, min_periods=2).mean()
            grid[f"pm25_roll_std_{win}d"] = grid["pm25"].shift(1).rolling(win, min_periods=2).std()
            grid[f"AOD_roll_mean_{win}d"] = grid["AOD"].shift(1).rolling(win, min_periods=2).mean()
            grid[f"AOD_roll_std_{win}d"] = grid["AOD"].shift(1).rolling(win, min_periods=2).std()
        grid["AOD_roll_max_7d"] = grid["AOD"].shift(1).rolling(7, min_periods=2).max()
        grid["pm25_roll_max_7d"] = grid["pm25"].shift(1).rolling(7, min_periods=2).max()

        high_aod_past = (grid["AOD"].shift(1) > 0.25)
        days_since = []
        counter = np.nan
        for flag in high_aod_past:
            if flag:
                counter = 1
            elif not np.isnan(counter):
                counter += 1
            days_since.append(counter)
        grid["days_since_high_aod"] = days_since

        obs_grid = grid[grid["is_observed"]].drop(columns=["is_observed"]).reset_index()
        out_frames.append(obs_grid)

    feat_df = pd.concat(out_frames, ignore_index=True)

    doy = feat_df["date"].dt.dayofyear
    dow = feat_df["date"].dt.dayofweek
    feat_df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat_df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feat_df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat_df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat_df["wind_speed"] = np.sqrt(feat_df["wind_u"] ** 2 + feat_df["wind_v"] ** 2)

    return feat_df.sort_values(["date", "id"]).reset_index(drop=True)


class FoldSafePreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free fold preprocessor: Sentinel-5P missingness indicators + median imputation + optional RobustScaler."""
    def __init__(self, feature_cols=None, s5p_cols=None, scale=False):
        self.feature_cols = feature_cols
        self.s5p_cols = s5p_cols
        self.scale = scale

    def fit(self, X, y=None):
        self.cols_ = list(self.feature_cols) if self.feature_cols is not None else list(X.columns)
        self.s5p_ = list(self.s5p_cols) if self.s5p_cols is not None else [c for c in S5P_INDICATOR_COLS if c in self.cols_]
        X_sub = X[self.cols_].copy()
        for c in self.s5p_:
            X_sub[f"{c}_isna"] = X_sub[c].isna().astype(np.float32)
        self.out_cols_ = list(X_sub.columns)
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_sub)
        if self.scale:
            self.scaler_ = RobustScaler()
            self.scaler_.fit(X_imp)
        else:
            self.scaler_ = None
        return self

    def transform(self, X):
        X_sub = X[self.cols_].copy()
        for c in self.s5p_:
            X_sub[f"{c}_isna"] = X_sub[c].isna().astype(np.float32)
        X_imp = self.imputer_.transform(X_sub)
        if self.scaler_ is not None:
            X_imp = self.scaler_.transform(X_imp)
        return pd.DataFrame(X_imp, columns=self.out_cols_, index=X.index)


def load_folds(folds_dir: str = "../folds") -> dict:
    folds = {}
    for scheme, fname in [
        ("temporal", "folds_temporal.json"),
        ("spatial", "folds_spatial.json"),
        ("standard", "folds_standard.json"),
    ]:
        with open(os.path.join(folds_dir, fname), "r", encoding="utf-8") as fp:
            folds[scheme] = json.load(fp)
    return folds
