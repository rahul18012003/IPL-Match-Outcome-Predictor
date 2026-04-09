"""
train.py — XGBoost Training Pipeline
======================================
Full training workflow:
    1. TimeSeriesSplit cross-validation (respects temporal ordering)
    2. Optuna hyperparameter search
    3. SHAP-based feature importance
    4. Saves model + feature list to disk

Run:
    python main.py --mode train
"""

import logging
import os
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.features.engineer import get_feature_columns

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class IPLModelTrainer:
    """
    Trains an XGBoost classifier on IPL match features.

    TimeSeriesSplit is used instead of standard k-fold to prevent data leakage
    — we never train on future matches to predict past ones.
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.model_dir = Path(config["paths"]["models"])
        self.fig_dir = Path(config["paths"]["figures"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.model: xgb.XGBClassifier = None
        self.feature_cols: list = None

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def train(self, feature_df: pd.DataFrame) -> Dict[str, float]:
        """
        Full training pipeline.

        Args:
            feature_df:  Output of FeatureEngineer.build().

        Returns:
            metrics:  Dict of evaluation metrics on hold-out test set.
        """
        X_train, X_test, y_train, y_test = self._split(feature_df)

        logger.info("Running Optuna hyperparameter search...")
        best_params = self._optuna_search(X_train, y_train)

        logger.info("Training final model on full training set...")
        self.model = self._build_model(best_params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        metrics = self._evaluate(X_test, y_test)
        logger.info(f"Test metrics: {metrics}")

        self._save(self.feature_cols)
        self._plot_shap(X_test)
        self._plot_feature_importance()

        return metrics

    def cross_validate(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        5-fold TimeSeriesSplit cross-validation.
        Returns per-fold metrics DataFrame.
        """
        self.feature_cols = get_feature_columns(feature_df)
        X = feature_df[self.feature_cols].values
        y = feature_df["team1_won"].values

        tscv = TimeSeriesSplit(n_splits=self.cfg["training"]["cv_folds"])
        fold_results = []

        base_params = self._default_params()

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            model = self._build_model(base_params)
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

            proba = model.predict_proba(X_val)[:, 1]
            preds = (proba >= 0.5).astype(int)

            fold_results.append({
                "fold": fold,
                "accuracy": accuracy_score(y_val, preds),
                "roc_auc": roc_auc_score(y_val, proba),
                "log_loss": log_loss(y_val, proba),
                "f1": f1_score(y_val, preds),
                "n_train": len(X_tr),
                "n_val": len(X_val),
            })
            logger.info(f"Fold {fold}: acc={fold_results[-1]['accuracy']:.3f}, auc={fold_results[-1]['roc_auc']:.3f}")

        results_df = pd.DataFrame(fold_results)
        logger.info(f"\nCV Summary:\n{results_df[['accuracy','roc_auc','log_loss','f1']].describe()}")
        return results_df

    # ------------------------------------------------------------------ #
    #  Private                                                             #
    # ------------------------------------------------------------------ #

    def _split(self, feature_df: pd.DataFrame) -> Tuple:
        """Temporal train/test split by season."""
        test_seasons = self.cfg["training"]["test_seasons"]
        self.feature_cols = get_feature_columns(feature_df)

        train_df = feature_df[~feature_df["season"].isin(test_seasons)]
        test_df = feature_df[feature_df["season"].isin(test_seasons)]

        logger.info(
            f"Train: {len(train_df)} matches | "
            f"Test: {len(test_df)} matches (seasons {test_seasons})"
        )

        X_train = train_df[self.feature_cols]
        X_test = test_df[self.feature_cols]
        y_train = train_df["team1_won"]
        y_test = test_df["team1_won"]

        return X_train, X_test, y_train, y_test

    def _optuna_search(self, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
        """Bayesian hyperparameter optimisation with Optuna."""
        tscv = TimeSeriesSplit(n_splits=3)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 800),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0.0, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0),
            }

            auc_scores = []
            for train_idx, val_idx in tscv.split(X_train):
                X_tr = X_train.iloc[train_idx]
                X_val = X_train.iloc[val_idx]
                y_tr = y_train.iloc[train_idx]
                y_val = y_train.iloc[val_idx]

                model = self._build_model(params)
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                proba = model.predict_proba(X_val)[:, 1]
                auc_scores.append(roc_auc_score(y_val, proba))

            return np.mean(auc_scores)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.cfg["training"]["optuna_trials"])

        logger.info(f"Best trial AUC: {study.best_value:.4f}")
        logger.info(f"Best params: {study.best_params}")
        return study.best_params

    def _build_model(self, params: dict) -> xgb.XGBClassifier:
        defaults = self._default_params()
        merged = {**defaults, **params}
        return xgb.XGBClassifier(
            **merged,
            use_label_encoder=False,
            eval_metric="logloss",
            early_stopping_rounds=self.cfg["model"]["early_stopping_rounds"],
            random_state=self.cfg["model"]["random_state"],
        )

    def _default_params(self) -> dict:
        m = self.cfg["model"]
        return {
            "n_estimators": m["n_estimators"],
            "max_depth": m["max_depth"],
            "learning_rate": m["learning_rate"],
            "subsample": m["subsample"],
            "colsample_bytree": m["colsample_bytree"],
        }

    def _evaluate(self, X_test, y_test) -> Dict[str, float]:
        proba = self.model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        return {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "log_loss": round(log_loss(y_test, proba), 4),
            "f1": round(f1_score(y_test, preds), 4),
        }

    def _save(self, feature_cols: list) -> None:
        joblib.dump(self.model, self.model_dir / "xgb_ipl_predictor.pkl")
        joblib.dump(feature_cols, self.model_dir / "feature_cols.pkl")
        logger.info(f"Model saved to {self.model_dir}")

    def _plot_shap(self, X_test: pd.DataFrame) -> None:
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_test)

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(self.fig_dir / "shap_importance.png", dpi=150)
        plt.close()
        logger.info("SHAP plot saved.")

    def _plot_feature_importance(self) -> None:
        importances = pd.Series(
            self.model.feature_importances_, index=self.feature_cols
        ).sort_values(ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(10, 6))
        importances.plot.barh(ax=ax, color="#E84B2F")
        ax.set_title("Top 15 Feature Importances (XGBoost)", fontsize=14)
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(self.fig_dir / "feature_importance.png", dpi=150)
        plt.close()
        logger.info("Feature importance plot saved.")
