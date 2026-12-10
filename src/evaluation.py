import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, R2, and MAPE (strictly valid since y_true > 0)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100.0)
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "mape": round(mape, 6),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> dict:
    """Compute 95% non-parametric bootstrap confidence intervals (10,000 resamples) for RMSE, MAE, R2."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))

    yt_b = y_true[idx]
    yp_b = y_pred[idx]
    err_b = yt_b - yp_b

    rmse_b = np.sqrt(np.mean(err_b ** 2, axis=1))
    mae_b = np.mean(np.abs(err_b), axis=1)
    ss_res = np.sum(err_b ** 2, axis=1)
    ss_tot = np.sum((yt_b - np.mean(yt_b, axis=1, keepdims=True)) ** 2, axis=1)
    r2_b = 1.0 - (ss_res / np.maximum(ss_tot, 1e-12))

    return {
        "rmse_ci_low": round(float(np.percentile(rmse_b, 2.5)), 6),
        "rmse_ci_high": round(float(np.percentile(rmse_b, 97.5)), 6),
        "mae_ci_low": round(float(np.percentile(mae_b, 2.5)), 6),
        "mae_ci_high": round(float(np.percentile(mae_b, 97.5)), 6),
        "r2_ci_low": round(float(np.percentile(r2_b, 2.5)), 6),
        "r2_ci_high": round(float(np.percentile(r2_b, 97.5)), 6),
    }


def get_model_size_kb(estimator) -> float:
    """Estimate serialized model size in KB."""
    try:
        raw = pickle.dumps(estimator)
        return round(len(raw) / 1024.0, 2)
    except Exception:
        return np.nan


def count_parameters(estimator) -> int:
    """Estimate learnable parameter or leaf/node count across sklearn, GBDT, statsmodels, and PyTorch models."""
    try:
        import torch.nn as nn
        if isinstance(estimator, nn.Module):
            return int(sum(p.numel() for p in estimator.parameters() if p.requires_grad))
    except ImportError:
        pass

    if hasattr(estimator, "coef_"):
        n_p = int(np.size(estimator.coef_))
        if hasattr(estimator, "intercept_"):
            n_p += int(np.size(estimator.intercept_))
        return n_p
    if hasattr(estimator, "estimators_"):
        try:
            return int(sum(getattr(t, "tree_", t).node_count for t in np.ravel(estimator.estimators_) if hasattr(t, "tree_")))
        except Exception:
            return int(len(estimator.estimators_))
    if hasattr(estimator, "get_booster"):
        try:
            df_trees = estimator.get_booster().trees_to_dataframe()
            return int(len(df_trees))
        except Exception:
            return -1
    if hasattr(estimator, "booster_"):
        try:
            return int(estimator.booster_.trees_to_dataframe().shape[0])
        except Exception:
            return -1
    if hasattr(estimator, "params"):
        return int(len(estimator.params))
    return -1


def compute_optimism_gaps(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Temporal and Spatial Optimism Gaps (Random RMSE - Temporal/Spatial RMSE) per model."""
    agg = results_df.groupby(["group", "model", "scheme"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"),
        mape_mean=("mape", "mean"),
    )
    piv = agg.pivot(index=["group", "model"], columns="scheme", values="rmse_mean").reset_index()
    if "standard" in piv.columns and "temporal" in piv.columns:
        piv["temporal_optimism_gap"] = (piv["standard"] - piv["temporal"]).round(6)
    if "standard" in piv.columns and "spatial" in piv.columns:
        piv["spatial_optimism_gap"] = (piv["standard"] - piv["spatial"]).round(6)
    return piv


def compare_models_statistically(results_df: pd.DataFrame, scheme: str = "temporal", alpha: float = 0.05) -> dict:
    """Run Friedman test across all models and pairwise Wilcoxon signed-rank tests with Bonferroni correction."""
    sub = results_df[results_df["scheme"] == scheme]
    piv = sub.pivot(index="fold", columns="model", values="rmse").dropna(axis=1)
    models = list(piv.columns)
    k = len(models)
    if k < 3:
        return {"friedman_stat": np.nan, "friedman_pval": np.nan, "pairwise": pd.DataFrame()}

    stat, pval = friedmanchisquare(*[piv[m].values for m in models])
    n_pairs = k * (k - 1) // 2
    bonf_alpha = alpha / max(n_pairs, 1)

    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            m1, m2 = models[i], models[j]
            diff = piv[m1].values - piv[m2].values
            if np.allclose(diff, 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_stat, w_p = wilcoxon(piv[m1].values, piv[m2].values)
            pairs.append({
                "model_a": m1,
                "model_b": m2,
                "mean_rmse_a": round(float(piv[m1].mean()), 4),
                "mean_rmse_b": round(float(piv[m2].mean()), 4),
                "wilcoxon_stat": round(float(w_stat), 4),
                "p_value": round(float(w_p), 6),
                "bonferroni_alpha": round(float(bonf_alpha), 6),
                "significant": bool(w_p < bonf_alpha),
            })
    return {
        "friedman_stat": round(float(stat), 4),
        "friedman_pval": round(float(pval), 6),
        "pairwise": pd.DataFrame(pairs),
    }
