import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.dl_models import TorchTabularRegressor

warnings.filterwarnings("ignore")
SEED = 42


def _extract_station_series(df_sub: pd.DataFrame, exog_cols=None):
    """Build daily regular target series (and optional exog DataFrame) per station id."""
    out = {}
    for gid, grp in df_sub.groupby("id", sort=False):
        grp = grp.sort_values("date").copy()
        full_dates = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        grid = grp.set_index("date").reindex(full_dates)
        y_s = grid["pm25"]
        ex_df = grid[exog_cols] if exog_cols else None
        out[gid] = (y_s, ex_df)
    return out


class StatsmodelsStationForecaster(BaseEstimator, RegressorMixin):
    """
    Fits per-station AR, MA, ARMA, ARIMA, SARIMA, or SARIMAX on training fold series
    and forecasts validation rows using causal 1-step-ahead filtering (apply/extend)
    where historical actuals are revealed strictly up to t-1.
    """
    def __init__(self, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), use_exog=False, exog_cols=None):
        self.order = order
        self.seasonal_order = seasonal_order
        self.use_exog = use_exog
        self.exog_cols = exog_cols or ["AOD", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]

    def fit(self, df_train: pd.DataFrame, y=None):
        df_train = df_train.copy()
        df_train["date"] = pd.to_datetime(df_train["date"])
        self.global_median_ = float(df_train["pm25"].median())
        self.station_models_ = {}
        self.station_medians_ = {}
        self.exog_medians_ = {c: float(df_train[c].median()) for c in self.exog_cols} if self.use_exog else {}

        station_data = _extract_station_series(df_train, self.exog_cols if self.use_exog else None)
        for gid, (y_s, ex_df) in station_data.items():
            y_clean = y_s.interpolate(limit=3).ffill().bfill()
            self.station_medians_[gid] = float(y_s.median()) if y_s.notna().any() else self.global_median_
            if len(y_clean.dropna()) < 25:
                continue
            try:
                if self.use_exog and ex_df is not None:
                    ex_clean = ex_df.copy()
                    for c in self.exog_cols:
                        ex_clean[c] = ex_clean[c].fillna(self.exog_medians_[c])
                    mod = SARIMAX(
                        y_clean.values,
                        exog=ex_clean.values,
                        order=self.order,
                        seasonal_order=self.seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                else:
                    mod = SARIMAX(
                        y_clean.values,
                        order=self.order,
                        seasonal_order=self.seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                res = mod.fit(disp=False, maxiter=50)
                self.station_models_[gid] = (res, y_s.index.max())
            except Exception:
                continue
        return self

    def predict(self, df_eval: pd.DataFrame) -> np.ndarray:
        df_eval = df_eval.copy()
        df_eval["date"] = pd.to_datetime(df_eval["date"])
        preds = np.full(len(df_eval), self.global_median_, dtype=np.float64)

        for gid, idx_grp in df_eval.groupby("id", sort=False).groups.items():
            sub = df_eval.loc[idx_grp].sort_values("date")
            fallback = self.station_medians_.get(gid, self.global_median_)
            if gid not in self.station_models_:
                preds[idx_grp] = fallback
                continue
            res, train_end = self.station_models_[gid]
            try:
                full_dates = pd.date_range(train_end + pd.Timedelta(days=1), sub["date"].max(), freq="D")
                if len(full_dates) == 0:
                    # In-sample / overlapping dates (e.g., Spatial or Random CV): use station median or one-step mean
                    preds[idx_grp] = fallback
                    continue
                grid = sub.set_index("date").reindex(full_dates)
                # Causal 1-step-ahead filtering using observed pm25 up to t-1
                y_obs_past = grid["pm25"].shift(1).fillna(fallback).values
                if self.use_exog:
                    ex_f = grid[self.exog_cols].copy()
                    for c in self.exog_cols:
                        ex_f[c] = ex_f[c].fillna(self.exog_medians_[c])
                    res_ext = res.append(y_obs_past, exog=ex_f.values, refit=False)
                    fc = res_ext.fittedvalues[-len(full_dates):]
                else:
                    res_ext = res.append(y_obs_past, refit=False)
                    fc = res_ext.fittedvalues[-len(full_dates):]
                fc_series = pd.Series(fc, index=full_dates)
                mapped = fc_series.reindex(sub["date"]).fillna(fallback).values
                # Clip extreme state-space divergence to safe physical range
                mapped = np.clip(mapped, 0.0, 500.0)
                preds[sub.index] = mapped
            except Exception:
                preds[idx_grp] = fallback
        return preds


class ProphetStationForecaster(BaseEstimator, RegressorMixin):
    """Per-station Prophet model with yearly/weekly seasonality and optional meteorological regressors."""
    def __init__(self, regressors=None, changepoint_prior_scale=0.05):
        self.regressors = regressors or ["AOD", "temperature_celsius", "pressure_mb"]
        self.changepoint_prior_scale = changepoint_prior_scale

    def fit(self, df_train: pd.DataFrame, y=None):
        from prophet import Prophet
        import logging
        logging.getLogger("prophet").setLevel(logging.ERROR)
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

        df_train = df_train.copy()
        df_train["date"] = pd.to_datetime(df_train["date"])
        self.global_median_ = float(df_train["pm25"].median())
        self.station_models_ = {}
        self.station_medians_ = {}
        self.reg_medians_ = {c: float(df_train[c].median()) for c in self.regressors}

        for gid, grp in df_train.groupby("id", sort=False):
            self.station_medians_[gid] = float(grp["pm25"].median())
            if len(grp) < 30:
                continue
            p_df = pd.DataFrame({"ds": grp["date"], "y": grp["pm25"]})
            for c in self.regressors:
                p_df[c] = grp[c].fillna(self.reg_medians_[c]).values
            try:
                m = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                    changepoint_prior_scale=self.changepoint_prior_scale,
                )
                for c in self.regressors:
                    m.add_regressor(c)
                m.fit(p_df)
                self.station_models_[gid] = m
            except Exception:
                continue
        return self

    def predict(self, df_eval: pd.DataFrame) -> np.ndarray:
        df_eval = df_eval.copy()
        df_eval["date"] = pd.to_datetime(df_eval["date"])
        preds = np.full(len(df_eval), self.global_median_, dtype=np.float64)

        for gid, idx_grp in df_eval.groupby("id", sort=False).groups.items():
            sub = df_eval.loc[idx_grp]
            fallback = self.station_medians_.get(gid, self.global_median_)
            if gid not in self.station_models_:
                preds[idx_grp] = fallback
                continue
            f_df = pd.DataFrame({"ds": sub["date"]})
            for c in self.regressors:
                f_df[c] = sub[c].fillna(self.reg_medians_[c]).values
            try:
                fc = self.station_models_[gid].predict(f_df)["yhat"].values
                preds[idx_grp] = np.clip(fc, 0.0, 500.0)
            except Exception:
                preds[idx_grp] = fallback
        return preds


def _woa_optimize_dl_params(X_tr, y_tr, arch="LSTM", n_whales=4, n_iter=3, seed=SEED):
    """
    Whale Optimization Algorithm (WOA) over continuous DL hyperparameters:
    [log10_lr in (-3.5, -2.3), dropout in (0.1, 0.4), hidden_idx in (0, 1)].
    """
    rng = np.random.default_rng(seed)
    lb = np.array([-3.5, 0.10, 0.0])
    ub = np.array([-2.3, 0.40, 1.0])
    whales = rng.uniform(lb, ub, size=(n_whales, 3))

    n = len(X_tr)
    split = max(1, int(0.8 * n))
    X_sub_tr, y_sub_tr = X_tr.iloc[:split], y_tr[:split]
    X_sub_va, y_sub_va = X_tr.iloc[split:], y_tr[split:]

    def eval_whale(pos):
        lr = float(10 ** pos[0])
        dropout = float(pos[1])
        hidden = 32 if pos[2] < 0.5 else 64
        reg = TorchTabularRegressor(
            arch=arch, hidden_size=hidden, dropout=dropout, lr=lr,
            max_epochs=6, patience=2, seed=seed
        )
        reg.fit(X_sub_tr, y_sub_tr)
        pred = reg.predict(X_sub_va)
        return float(np.sqrt(np.mean((y_sub_va - pred) ** 2)))

    fitness = np.array([eval_whale(w) for w in whales])
    best_idx = int(np.argmin(fitness))
    best_pos = whales[best_idx].copy()
    best_fit = fitness[best_idx]

    for t in range(n_iter):
        a = 2.0 * (1.0 - t / max(1, n_iter))
        for i in range(n_whales):
            r1, r2 = rng.random(), rng.random()
            A = 2.0 * a * r1 - a
            C = 2.0 * r2
            p = rng.random()
            l = rng.uniform(-1.0, 1.0)
            if p < 0.5:
                if abs(A) < 1.0:
                    D = abs(C * best_pos - whales[i])
                    whales[i] = best_pos - A * D
                else:
                    rand_w = whales[rng.integers(0, n_whales)]
                    D = abs(C * rand_w - whales[i])
                    whales[i] = rand_w - A * D
            else:
                D_prime = abs(best_pos - whales[i])
                whales[i] = D_prime * np.exp(l) * np.cos(2.0 * np.pi * l) + best_pos
            whales[i] = np.clip(whales[i], lb, ub)
            fit_i = eval_whale(whales[i])
            if fit_i < best_fit:
                best_fit = fit_i
                best_pos = whales[i].copy()

    return {
        "lr": float(10 ** best_pos[0]),
        "dropout": float(best_pos[1]),
        "hidden_size": 32 if best_pos[2] < 0.5 else 64,
    }


class HybridDecompositionForecaster(BaseEstimator, RegressorMixin):
    """
    Two-stage residual decomposition hybrid (Section 6.5.2 G23):
    Stage 1: Classical linear time-series model (ARIMA or SARIMA) captures linear trend/autocorrelation.
    Stage 2: Deep neural network (WOA-LSTM or BiLSTM) models nonlinear residuals using exogenous predictors.
    """
    def __init__(self, ts_type="ARIMA", dl_arch="LSTM", use_woa=True, seed=SEED):
        self.ts_type = ts_type
        self.dl_arch = dl_arch
        self.use_woa = use_woa
        self.seed = seed

    def fit(self, df_train: pd.DataFrame, X_tr_scaled: pd.DataFrame, y_tr: np.ndarray):
        order = (1, 1, 1) if self.ts_type == "ARIMA" else (1, 0, 1)
        s_order = (0, 0, 0, 0) if self.ts_type == "ARIMA" else (1, 0, 1, 7)
        self.ts_model_ = StatsmodelsStationForecaster(order=order, seasonal_order=s_order, use_exog=False)
        self.ts_model_.fit(df_train)

        # Compute linear baseline prediction on training rows (using station median fallback where needed)
        ts_tr_pred = np.array([
            self.ts_model_.station_medians_.get(gid, self.ts_model_.global_median_)
            for gid in df_train["id"]
        ], dtype=np.float64)
        for gid, idx_grp in df_train.groupby("id", sort=False).groups.items():
            if gid in self.ts_model_.station_models_:
                res, _ = self.ts_model_.station_models_[gid]
                fv = res.fittedvalues
                if len(fv) >= len(idx_grp):
                    ts_tr_pred[idx_grp] = fv[-len(idx_grp):]

        residuals = y_tr - ts_tr_pred
        if self.use_woa:
            self.best_dl_params_ = _woa_optimize_dl_params(X_tr_scaled, residuals, arch=self.dl_arch, seed=self.seed)
        else:
            self.best_dl_params_ = {"lr": 1e-3, "dropout": 0.2, "hidden_size": 64}

        self.dl_model_ = TorchTabularRegressor(
            arch=self.dl_arch,
            hidden_size=self.best_dl_params_["hidden_size"],
            dropout=self.best_dl_params_["dropout"],
            lr=self.best_dl_params_["lr"],
            max_epochs=20,
            patience=4,
            seed=self.seed,
        )
        self.dl_model_.fit(X_tr_scaled, residuals)
        return self

    def predict(self, df_eval: pd.DataFrame, X_eval_scaled: pd.DataFrame) -> np.ndarray:
        ts_pred = self.ts_model_.predict(df_eval)
        res_pred = self.dl_model_.predict(X_eval_scaled)
        return np.clip(ts_pred + res_pred, 0.0, 500.0)
