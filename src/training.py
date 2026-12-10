import os
import json
import time
import copy
import warnings
import numpy as np
import pandas as pd
import optuna

from sklearn.linear_model import Lasso, ElasticNet, HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    VotingRegressor,
    StackingRegressor,
    BaggingRegressor,
    AdaBoostRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.preprocessing import FoldSafePreprocessor
from src.evaluation import compute_metrics, get_model_size_kb, count_parameters
from src.dl_models import TorchTabularRegressor
from src.ts_models import (
    StatsmodelsStationForecaster,
    ProphetStationForecaster,
    HybridDecompositionForecaster,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42


def get_model_catalog(seed: int = SEED) -> list:
    """
    Define all candidate models across Groups G1-G26 with search spaces and strategy tags.
    Note: CatBoost (G10) is excluded gracefully if unavailable on Python 3.15.
    """
    catalog = [
        # Linear & Robust (G1-G3)
        {
            "group": "G1_Lasso",
            "model": "Lasso",
            "family": "Linear/Robust",
            "scale": True,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [{"alpha": a, "max_iter": 3000, "random_state": seed} for a in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]],
            "builder": lambda p: Lasso(**p),
        },
        {
            "group": "G2_ElasticNet",
            "model": "ElasticNet",
            "family": "Linear/Robust",
            "scale": True,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"alpha": a, "l1_ratio": l1, "max_iter": 3000, "random_state": seed}
                for a in [1e-3, 1e-2, 1e-1]
                for l1 in [0.1, 0.5, 0.9]
            ],
            "builder": lambda p: ElasticNet(**p),
        },
        {
            "group": "G3_Huber",
            "model": "HuberRegressor",
            "family": "Linear/Robust",
            "scale": True,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"epsilon": eps, "alpha": a, "max_iter": 500}
                for eps in [1.1, 1.35, 1.75]
                for a in [1e-3, 1e-2, 1e-1]
            ],
            "builder": lambda p: HuberRegressor(**p),
        },
        # Kernel & Instance-Based (G4-G5)
        {
            "group": "G4_KNN",
            "model": "KNN",
            "family": "Kernel/Instance",
            "scale": True,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"n_neighbors": k, "weights": w, "metric": m, "n_jobs": -1}
                for k in [5, 15, 31]
                for w in ["uniform", "distance"]
                for m in ["euclidean", "manhattan"]
            ],
            "builder": lambda p: KNeighborsRegressor(**p),
        },
        {
            "group": "G5_SVR",
            "model": "SVR",
            "family": "Kernel/Instance",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 8,
            "max_train_rows": 10000,
            "space": lambda trial: {
                "C": trial.suggest_float("C", 0.5, 20.0, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.05, 0.5),
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
                "kernel": "rbf",
            },
            "builder": lambda p: SVR(**p),
        },
        # Tree Ensembles (G6-G9; CatBoost G10 checked dynamically)
        {
            "group": "G6_ExtraTrees",
            "model": "ExtraTrees",
            "family": "Tree Ensembles",
            "scale": False,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 10,
            "space": lambda trial: {
                "n_estimators": trial.suggest_categorical("n_estimators", [150, 250]),
                "max_depth": trial.suggest_categorical("max_depth", [10, 16, None]),
                "min_samples_split": trial.suggest_categorical("min_samples_split", [2, 5, 10]),
                "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4]),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.7]),
                "random_state": seed,
                "n_jobs": -1,
            },
            "builder": lambda p: ExtraTreesRegressor(**p),
        },
        {
            "group": "G7_GradientBoosting",
            "model": "GradientBoosting",
            "family": "Tree Ensembles",
            "scale": False,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 10,
            "space": lambda trial: {
                "n_estimators": trial.suggest_categorical("n_estimators", [100, 200]),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "subsample": trial.suggest_categorical("subsample", [0.8, 1.0]),
                "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [2, 5]),
                "random_state": seed,
            },
            "builder": lambda p: GradientBoostingRegressor(**p),
        },
        {
            "group": "G8_XGBoost",
            "model": "XGBoost",
            "family": "Tree Ensembles",
            "scale": False,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 12,
            "space": lambda trial: {
                "n_estimators": trial.suggest_categorical("n_estimators", [200, 350]),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
                "random_state": seed,
                "n_jobs": -1,
                "verbosity": 0,
            },
            "builder": lambda p: XGBRegressor(**p),
        },
        {
            "group": "G9_LightGBM",
            "model": "LightGBM",
            "family": "Tree Ensembles",
            "scale": False,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 12,
            "space": lambda trial: {
                "n_estimators": trial.suggest_categorical("n_estimators", [200, 350]),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_categorical("max_depth", [-1, 5, 8]),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
                "random_state": seed,
                "n_jobs": -1,
                "verbose": -1,
            },
            "builder": lambda p: LGBMRegressor(**p),
        },
        # Classical Time Series (G11-G13)
        {
            "group": "G11_AR_MA_ARMA",
            "model": "AR",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [{"order": (p, 0, 0), "seasonal_order": (0, 0, 0, 0), "use_exog": False} for p in [1, 2, 3]],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G11_AR_MA_ARMA",
            "model": "MA",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [{"order": (0, 0, q), "seasonal_order": (0, 0, 0, 0), "use_exog": False} for q in [1, 2]],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G11_AR_MA_ARMA",
            "model": "ARMA",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [
                {"order": (p, 0, q), "seasonal_order": (0, 0, 0, 0), "use_exog": False}
                for p in [1, 2] for q in [1, 2]
            ],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G12_ARIMA_SARIMA_SARIMAX",
            "model": "ARIMA",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [
                {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 0), "use_exog": False},
                {"order": (2, 1, 1), "seasonal_order": (0, 0, 0, 0), "use_exog": False},
            ],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G12_ARIMA_SARIMA_SARIMAX",
            "model": "SARIMA",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [
                {"order": (1, 0, 1), "seasonal_order": (1, 0, 1, 7), "use_exog": False},
                {"order": (1, 1, 1), "seasonal_order": (1, 0, 0, 7), "use_exog": False},
            ],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G12_ARIMA_SARIMA_SARIMAX",
            "model": "SARIMAX",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [
                {"order": (1, 0, 1), "seasonal_order": (1, 0, 1, 7), "use_exog": True},
                {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 0), "use_exog": True},
            ],
            "builder": lambda p: StatsmodelsStationForecaster(**p),
        },
        {
            "group": "G13_Prophet",
            "model": "Prophet",
            "family": "Classical Time Series",
            "scale": False,
            "kind": "ts",
            "strategy": "grid",
            "grid": [
                {"changepoint_prior_scale": 0.05},
                {"changepoint_prior_scale": 0.2},
            ],
            "builder": lambda p: ProphetStationForecaster(**p),
        },
        # Deep Learning (G14-G21)
        {
            "group": "G14_MLP",
            "model": "MLP",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "MLP",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G15_LSTM",
            "model": "LSTM",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "LSTM",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "num_layers": trial.suggest_categorical("num_layers", [1, 2]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G16_GRU",
            "model": "GRU",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "GRU",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "num_layers": trial.suggest_categorical("num_layers", [1, 2]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G17_BiLSTM",
            "model": "BiLSTM",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "BiLSTM",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "num_layers": 1,
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G18_CNN1D",
            "model": "1D-CNN",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "CNN1D",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G19_Transformer",
            "model": "Transformer",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "Transformer",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "num_layers": trial.suggest_categorical("num_layers", [1, 2]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G20_PatchTST",
            "model": "PatchTST",
            "family": "Deep Learning",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "PatchTST",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        # Hybrid Models (G22-G23)
        {
            "group": "G22_CNN_LSTM",
            "model": "CNN-LSTM",
            "family": "Hybrid",
            "scale": True,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 6,
            "space": lambda trial: {
                "arch": "CNN_LSTM",
                "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.35),
                "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                "max_epochs": 20,
                "patience": 4,
                "seed": seed,
            },
            "builder": lambda p: TorchTabularRegressor(**p),
        },
        {
            "group": "G23_DecompositionHybrid",
            "model": "ARIMA-WOA-LSTM",
            "family": "Hybrid",
            "scale": True,
            "kind": "hybrid",
            "strategy": "grid",
            "grid": [{"ts_type": "ARIMA", "dl_arch": "LSTM", "use_woa": True, "seed": seed}],
            "builder": lambda p: HybridDecompositionForecaster(**p),
        },
        {
            "group": "G23_DecompositionHybrid",
            "model": "SARIMA-BiLSTM",
            "family": "Hybrid",
            "scale": True,
            "kind": "hybrid",
            "strategy": "grid",
            "grid": [{"ts_type": "SARIMA", "dl_arch": "BiLSTM", "use_woa": False, "seed": seed}],
            "builder": lambda p: HybridDecompositionForecaster(**p),
        },
        # Ensemble Learning (G24-G26)
        {
            "group": "G24_Voting",
            "model": "VotingRegressor",
            "family": "Ensemble Learning",
            "scale": False,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"weights": [1, 1, 1]},
                {"weights": [1, 2, 2]},
            ],
            "builder": lambda p: VotingRegressor(
                estimators=[
                    ("et", ExtraTreesRegressor(n_estimators=150, max_depth=14, random_state=seed, n_jobs=-1)),
                    ("xgb", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=seed, n_jobs=-1, verbosity=0)),
                    ("lgbm", LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, subsample=0.8, random_state=seed, n_jobs=-1, verbose=-1)),
                ],
                weights=p["weights"],
                n_jobs=-1,
            ),
        },
        {
            "group": "G25_Stacking",
            "model": "StackingRegressor",
            "family": "Ensemble Learning",
            "scale": False,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"final_alpha": 1.0},
                {"final_alpha": 10.0},
            ],
            "builder": lambda p: StackingRegressor(
                estimators=[
                    ("et", ExtraTreesRegressor(n_estimators=120, max_depth=12, random_state=seed, n_jobs=-1)),
                    ("xgb", XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=seed, n_jobs=-1, verbosity=0)),
                    ("lgbm", LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, subsample=0.8, random_state=seed, n_jobs=-1, verbose=-1)),
                ],
                final_estimator=Ridge(alpha=p["final_alpha"]),
                cv=3,
                n_jobs=-1,
            ),
        },
        {
            "group": "G26_Bagging_Boosting",
            "model": "Bagging_DT",
            "family": "Ensemble Learning",
            "scale": False,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"n_estimators": 80, "max_samples": 0.8, "max_depth": 12},
                {"n_estimators": 120, "max_samples": 1.0, "max_depth": 16},
            ],
            "builder": lambda p: BaggingRegressor(
                estimator=DecisionTreeRegressor(max_depth=p["max_depth"], random_state=seed),
                n_estimators=p["n_estimators"],
                max_samples=p["max_samples"],
                random_state=seed,
                n_jobs=-1,
            ),
        },
        {
            "group": "G26_Bagging_Boosting",
            "model": "AdaBoost",
            "family": "Ensemble Learning",
            "scale": False,
            "kind": "tabular",
            "strategy": "grid",
            "grid": [
                {"n_estimators": 80, "learning_rate": 0.05, "loss": "linear"},
                {"n_estimators": 120, "learning_rate": 0.1, "loss": "square"},
            ],
            "builder": lambda p: AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=5, random_state=seed),
                n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"],
                loss=p["loss"],
                random_state=seed,
            ),
        },
    ]

    try:
        from catboost import CatBoostRegressor
        catalog.append({
            "group": "G10_CatBoost",
            "model": "CatBoost",
            "family": "Tree Ensembles",
            "scale": False,
            "kind": "tabular",
            "strategy": "optuna",
            "n_trials": 10,
            "space": lambda trial: {
                "iterations": trial.suggest_categorical("iterations", [250, 400]),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "depth": trial.suggest_int("depth", 4, 7),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "random_seed": seed,
                "verbose": 0,
            },
            "builder": lambda p: CatBoostRegressor(**p),
        })
    except ImportError:
        pass

    return catalog


def _eval_candidate(spec: dict, params: dict, dev_df: pd.DataFrame, tune_folds: list, feature_cols: list, s5p_cols: list) -> float:
    """Evaluate a single hyperparameter candidate across tuning folds (Temporal Folds 2, 3, 4)."""
    rmses = []
    for f in tune_folds:
        tr_idx, va_idx = f["train_idx"], f["val_idx"]
        df_tr = dev_df.iloc[tr_idx].reset_index(drop=True)
        df_va = dev_df.iloc[va_idx].reset_index(drop=True)
        y_tr = df_tr["pm25"].values
        y_va = df_va["pm25"].values

        est = spec["builder"](params)
        if spec["kind"] == "ts":
            est.fit(df_tr)
            preds = est.predict(df_va)
        else:
            prep = FoldSafePreprocessor(feature_cols=feature_cols, s5p_cols=s5p_cols, scale=spec["scale"])
            X_tr = prep.fit_transform(df_tr[feature_cols])
            X_va = prep.transform(df_va[feature_cols])
            if spec.get("max_train_rows") and len(X_tr) > spec["max_train_rows"]:
                X_tr = X_tr.iloc[-spec["max_train_rows"]:]
                y_tr = y_tr[-spec["max_train_rows"]:]
            if spec["kind"] == "hybrid":
                est.fit(df_tr, X_tr, y_tr)
                preds = est.predict(df_va, X_va)
            else:
                est.fit(X_tr, y_tr)
                preds = est.predict(X_va)

        rmses.append(compute_metrics(y_va, preds)["rmse"])
    return float(np.mean(rmses))


def tune_all_models(catalog: list, dev_df: pd.DataFrame, temporal_folds: list, feature_cols: list, s5p_cols: list, seed: int = SEED):
    """
    Run HPO on Temporal CV folds (last 3 expanding folds for efficiency & stability),
    retain top-3 configurations per model, and run parameter-perturbation robustness check.
    """
    tune_folds = temporal_folds[-3:]
    hp_records = []
    best_configs = {}

    for spec in catalog:
        mname = spec["model"]
        t0 = time.perf_counter()
        trials_log = []

        if spec["strategy"] == "grid":
            for rank_i, p in enumerate(spec["grid"]):
                score = _eval_candidate(spec, p, dev_df, tune_folds, feature_cols, s5p_cols)
                trials_log.append({"params": p, "tune_rmse": score})
        else:
            sampler = optuna.samplers.TPESampler(seed=seed)
            study = optuna.create_study(direction="minimize", sampler=sampler)

            def objective(trial):
                p = spec["space"](trial)
                score = _eval_candidate(spec, p, dev_df, tune_folds, feature_cols, s5p_cols)
                trials_log.append({"params": p, "tune_rmse": score})
                return score

            study.optimize(objective, n_trials=spec["n_trials"])

        trials_log.sort(key=lambda x: x["tune_rmse"])
        top3 = trials_log[:3]
        best_p = top3[0]["params"]
        best_rmse = top3[0]["tune_rmse"]

        # Parameter-perturbation robustness check (Section 6.5): perturb first numeric param by +10%
        perturbed_p = copy.deepcopy(best_p)
        perturbed_flag = False
        for k, v in perturbed_p.items():
            if isinstance(v, float) and k not in ["random_state", "seed"]:
                perturbed_p[k] = v * 1.10
                perturbed_flag = True
                break
            elif isinstance(v, int) and k not in ["random_state", "seed", "n_jobs", "verbose", "verbosity", "num_layers", "max_iter"] and v > 2:
                perturbed_p[k] = max(1, int(round(v * 1.10)))
                perturbed_flag = True
                break
        if perturbed_flag:
            pert_rmse = _eval_candidate(spec, perturbed_p, dev_df, tune_folds, feature_cols, s5p_cols)
            pert_delta_pct = round((pert_rmse - best_rmse) / max(best_rmse, 1e-8) * 100.0, 3)
        else:
            pert_rmse = best_rmse
            pert_delta_pct = 0.0

        elapsed = round(time.perf_counter() - t0, 2)
        best_configs[mname] = best_p

        for rank_idx, entry in enumerate(top3, start=1):
            hp_records.append({
                "group": spec["group"],
                "model": mname,
                "family": spec["family"],
                "strategy": spec["strategy"],
                "rank": rank_idx,
                "tune_rmse": round(entry["tune_rmse"], 6),
                "params_json": json.dumps(entry["params"], default=str),
                "perturbed_rmse": round(pert_rmse, 6) if rank_idx == 1 else np.nan,
                "perturbation_delta_pct": pert_delta_pct if rank_idx == 1 else np.nan,
                "tune_time_sec": elapsed if rank_idx == 1 else np.nan,
            })
        print(f"[Tuned] {mname:18s} | best_rmse={best_rmse:.4f} | pert_delta={pert_delta_pct:+.2f}% | {elapsed:.1f}s")

    return pd.DataFrame(hp_records), best_configs
