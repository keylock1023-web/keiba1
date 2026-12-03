"""STEP 5 & 6: LightGBM による勝率予測モデル（および順位学習モデル）の構築・時系列検証・保存モジュール."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import MODELS_DIR, OUTPUTS_DIR, ensure_directories
from src.evaluation import evaluate_predictions, normalize_race_probabilities, save_evaluation_report
from src.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    DEFAULT_FEATURES_PARQUET_PATH,
    FEATURE_LABELS_JA,
    load_feature_dataset,
    verify_no_leakage_in_features,
)

DEFAULT_MODEL_PATH = MODELS_DIR / "lgbm_win_model.joblib"
DEFAULT_EVAL_REPORT_PATH = OUTPUTS_DIR / "model_evaluation_report.json"


def split_by_time(
    df: pd.DataFrame,
    train_start: str = "2010-01-01",
    train_end: str = "2018-12-31",
    valid_start: str = "2019-01-01",
    valid_end: str = "2019-12-31",
    test_start: str = "2020-01-01",
    test_end: str = "2021-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """厳密な時系列分割（Train < Valid < Test）を行う（期間重複や逆転は例外を送出）."""
    if not (train_start <= train_end < valid_start <= valid_end < test_start <= test_end):
        raise ValueError(
            "時系列分割の期間設定が不正です。Train <= TrainEnd < ValidStart <= ValidEnd < TestStart <= TestEnd "
            f"となるよう指定してください: train=({train_start}..{train_end}), "
            f"valid=({valid_start}..{valid_end}), test=({test_start}..{test_end})"
        )

    # 目的変数（着順）が確定している行のみ学習・評価対象
    labeled = df[df["target_win"].notna()].copy()
    dates = labeled["race_date"].astype(str)

    train_df = labeled[(dates >= train_start) & (dates <= train_end)].copy()
    valid_df = labeled[(dates >= valid_start) & (dates <= valid_end)].copy()
    test_df = labeled[(dates >= test_start) & (dates <= test_end)].copy()

    if train_df.empty or valid_df.empty or test_df.empty:
        raise ValueError(
            f"時系列分割後のデータが空です: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}。"
            "収録期間内の日付を指定してください。"
        )
    return train_df, valid_df, test_df


def prepare_model_matrix(
    df: pd.DataFrame,
    feature_cols: list[str] = ALL_FEATURE_COLUMNS,
    categorical_cols: list[str] = CATEGORICAL_FEATURE_COLUMNS,
    category_maps: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """LightGBM 入力用の特徴量行列を作成する（学習時のカテゴリ語彙を固定して未知値を安全に NaN 化）."""
    verify_no_leakage_in_features(feature_cols)

    X = df[feature_cols].copy()
    fitted_maps: dict[str, list[str]] = {}

    for col in feature_cols:
        if col in categorical_cols:
            s = X[col].astype("object")
            if category_maps is None:
                cats = sorted(s.dropna().astype(str).unique().tolist())
            else:
                cats = category_maps.get(col, [])
            fitted_maps[col] = cats
            X[col] = pd.Categorical(s.where(s.isna(), s.astype(str)), categories=cats)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float32")

    return X, fitted_maps


def compute_composite_score(
    df: pd.DataFrame,
    prob_col: str = "predicted_win_prob",
    race_id_col: str = "race_id",
) -> pd.Series:
    """レース内での相対的な勝率優位性を 0〜100 の総合評価スコア（偏差値ベース）に変換する."""
    p = pd.to_numeric(df[prob_col], errors="coerce").clip(1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p))
    mean_l = logit.groupby(df[race_id_col], sort=False).transform("mean")
    std_l = logit.groupby(df[race_id_col], sort=False).transform("std").fillna(1.0).clip(lower=0.25)
    score = 50.0 + 12.0 * (logit - mean_l) / std_l
    return score.clip(0.0, 100.0).round(1)


def _predict_raw_scores(
    model: lgb.LGBMModel,
    X: pd.DataFrame,
    model_type: Literal["binary", "lambdarank"],
) -> np.ndarray:
    """モデル種別に応じて生確率またはシグモイド変換スコアを返す."""
    if model_type == "binary":
        return model.predict_proba(X)[:, 1]
    raw_margin = model.predict(X)
    # 順位学習スコアをロジスティック変換して正値化（レース内正規化で勝率化）
    return 1.0 / (1.0 + np.exp(-np.clip(raw_margin, -20.0, 20.0)))


def attach_predictions(
    df: pd.DataFrame,
    model: lgb.LGBMModel,
    feature_cols: list[str],
    categorical_cols: list[str],
    category_maps: dict[str, list[str]],
    model_type: Literal["binary", "lambdarank"] = "binary",
    norm_method: str = "proportional",
    top3_model: lgb.LGBMModel | None = None,
) -> pd.DataFrame:
    """DataFrame に対して生確率・レース内正規化勝率・直接3着内確率・予測順位・総合評価スコアを付与する."""
    X, _ = prepare_model_matrix(
        df,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        category_maps=category_maps,
    )
    out = df.copy()
    out["raw_win_prob"] = _predict_raw_scores(model, X, model_type=model_type)
    out["predicted_win_prob"] = normalize_race_probabilities(
        out,
        raw_prob_col="raw_win_prob",
        race_id_col="race_id",
        method=norm_method,
    )
    if top3_model is not None:
        out["predicted_top3_prob"] = np.clip(top3_model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    out["composite_score"] = compute_composite_score(out, prob_col="predicted_win_prob")
    # レース内で勝率降順の予測順位
    out["predicted_rank"] = (
        out.groupby("race_id", sort=False)["predicted_win_prob"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return out


def extract_feature_importance(
    model: lgb.LGBMModel,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Gain および Split ベースの特徴量重要度テーブルを返す."""
    booster = model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    total_gain = float(np.sum(gain)) or 1.0
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "feature_ja": [FEATURE_LABELS_JA.get(c, c) for c in feature_cols],
            "importance_gain": gain,
            "importance_gain_pct": np.round(gain / total_gain * 100.0, 3),
            "importance_split": split,
        }
    ).sort_values("importance_gain", ascending=False, ignore_index=True)
    return imp_df


def train_and_evaluate(
    df: pd.DataFrame,
    train_start: str = "2010-01-01",
    train_end: str = "2018-12-31",
    valid_start: str = "2019-01-01",
    valid_end: str = "2019-12-31",
    test_start: str = "2020-01-01",
    test_end: str = "2021-12-31",
    model_type: Literal["binary", "lambdarank"] = "binary",
    norm_method: str = "proportional",
    params_override: dict[str, Any] | None = None,
    model_save_path: Path | None = DEFAULT_MODEL_PATH,
    eval_save_path: Path | None = DEFAULT_EVAL_REPORT_PATH,
) -> dict[str, Any]:
    """時系列分割で LightGBM モデルを学習・検証・テスト評価し、成果物を保存する."""
    ensure_directories()
    verify_no_leakage_in_features(ALL_FEATURE_COLUMNS)

    train_df, valid_df, test_df = split_by_time(
        df,
        train_start=train_start,
        train_end=train_end,
        valid_start=valid_start,
        valid_end=valid_end,
        test_start=test_start,
        test_end=test_end,
    )

    X_train, category_maps = prepare_model_matrix(train_df)
    X_valid, _ = prepare_model_matrix(valid_df, category_maps=category_maps)
    y_train = train_df["target_win"].astype(int).to_numpy()
    y_valid = valid_df["target_win"].astype(int).to_numpy()

    base_params: dict[str, Any] = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params_override:
        base_params.update(params_override)

    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]

    if model_type == "binary":
        model: lgb.LGBMModel = lgb.LGBMClassifier(objective="binary", **base_params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )
    elif model_type == "lambdarank":
        # レース単位での順位学習（1着=3, 2着=2, 3着=1, 4着以下=0）
        train_df = train_df.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
        valid_df = valid_df.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
        X_train, category_maps = prepare_model_matrix(train_df)
        X_valid, _ = prepare_model_matrix(valid_df, category_maps=category_maps)

        def _make_relevance(frame: pd.DataFrame) -> np.ndarray:
            fp = pd.to_numeric(frame["finish_position"], errors="coerce")
            return np.where(fp == 1, 3, np.where(fp == 2, 2, np.where(fp == 3, 1, 0))).astype(int)

        train_groups = train_df.groupby("race_id", sort=False).size().to_numpy()
        valid_groups = valid_df.groupby("race_id", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(objective="lambdarank", **base_params)
        model.fit(
            X_train,
            _make_relevance(train_df),
            group=train_groups,
            eval_set=[(X_valid, _make_relevance(valid_df))],
            eval_group=[valid_groups],
            eval_at=[1, 3],
            callbacks=callbacks,
        )
    else:
        raise ValueError(f"未対応のモデルタイプです: {model_type}")

    # 補助モデル: 3着以内（複勝圏）直接予測モデル（Harville近似より校正精度が高く複勝・ワイド評価を強化）
    top3_model: lgb.LGBMClassifier | None = None
    if "finish_position" in train_df.columns and "finish_position" in valid_df.columns:
        y_train_t3 = (pd.to_numeric(train_df["finish_position"], errors="coerce") <= 3).astype(int).to_numpy()
        y_valid_t3 = (pd.to_numeric(valid_df["finish_position"], errors="coerce") <= 3).astype(int).to_numpy()
        if len(np.unique(y_train_t3)) == 2 and len(np.unique(y_valid_t3)) == 2:
            top3_model = lgb.LGBMClassifier(objective="binary", **base_params)
            top3_model.fit(
                X_train,
                y_train_t3,
                eval_set=[(X_valid, y_valid_t3)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )

    # 検証・テストデータに対する予測と厳密評価
    valid_pred = attach_predictions(
        valid_df,
        model=model,
        feature_cols=ALL_FEATURE_COLUMNS,
        categorical_cols=CATEGORICAL_FEATURE_COLUMNS,
        category_maps=category_maps,
        model_type=model_type,
        norm_method=norm_method,
        top3_model=top3_model,
    )
    test_pred = attach_predictions(
        test_df,
        model=model,
        feature_cols=ALL_FEATURE_COLUMNS,
        categorical_cols=CATEGORICAL_FEATURE_COLUMNS,
        category_maps=category_maps,
        model_type=model_type,
        norm_method=norm_method,
        top3_model=top3_model,
    )

    valid_eval = evaluate_predictions(valid_pred)
    test_eval = evaluate_predictions(test_pred)
    importance_df = extract_feature_importance(model, ALL_FEATURE_COLUMNS)

    split_summary = {
        "train": {
            "start": train_start,
            "end": train_end,
            "actual_min": str(train_df["race_date"].min()),
            "actual_max": str(train_df["race_date"].max()),
            "rows": int(len(train_df)),
            "races": int(train_df["race_id"].nunique()),
        },
        "valid": {
            "start": valid_start,
            "end": valid_end,
            "actual_min": str(valid_df["race_date"].min()),
            "actual_max": str(valid_df["race_date"].max()),
            "rows": int(len(valid_df)),
            "races": int(valid_df["race_id"].nunique()),
        },
        "test": {
            "start": test_start,
            "end": test_end,
            "actual_min": str(test_df["race_date"].min()),
            "actual_max": str(test_df["race_date"].max()),
            "rows": int(len(test_df)),
            "races": int(test_df["race_id"].nunique()),
        },
    }

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    artifact: dict[str, Any] = {
        "model": model,
        "top3_model": top3_model,
        "model_type": model_type,
        "norm_method": norm_method,
        "best_iteration": int(getattr(model, "best_iteration_", base_params["n_estimators"]) or base_params["n_estimators"]),
        "feature_cols": ALL_FEATURE_COLUMNS,
        "categorical_cols": CATEGORICAL_FEATURE_COLUMNS,
        "category_maps": category_maps,
        "params": base_params,
        "split_summary": split_summary,
        "valid_evaluation": valid_eval,
        "test_evaluation": test_eval,
        "feature_importance": importance_df.to_dict(orient="records"),
        "trained_at_utc": trained_at,
    }

    if model_save_path is not None:
        model_save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, model_save_path)

    eval_report = {
        "trained_at_utc": trained_at,
        "model_type": model_type,
        "norm_method": norm_method,
        "best_iteration": artifact["best_iteration"],
        "split_summary": split_summary,
        "valid_evaluation": valid_eval,
        "test_evaluation": test_eval,
        "top20_feature_importance": importance_df.head(20).to_dict(orient="records"),
    }
    if eval_save_path is not None:
        save_evaluation_report(eval_report, eval_save_path)

    return artifact


def load_model_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """保存済みモデルバンドルを読み込む."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"学習済みモデルが見つかりません: {model_path}。先にモデル学習を実行してください。"
        )
    return joblib.load(model_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 勝率予測モデルの学習・時系列検証")
    parser.add_argument("--train-start", default="2010-01-01")
    parser.add_argument("--train-end", default="2018-12-31")
    parser.add_argument("--valid-start", default="2019-01-01")
    parser.add_argument("--valid-end", default="2019-12-31")
    parser.add_argument("--test-start", default="2020-01-01")
    parser.add_argument("--test-end", default="2021-12-31")
    parser.add_argument("--model-type", choices=["binary", "lambdarank"], default="binary")
    parser.add_argument("--norm-method", choices=["proportional", "softmax_logit"], default="proportional")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    feat_df = load_feature_dataset(DEFAULT_FEATURES_PARQUET_PATH)
    artifact = train_and_evaluate(
        feat_df,
        train_start=args.train_start,
        train_end=args.train_end,
        valid_start=args.valid_start,
        valid_end=args.valid_end,
        test_start=args.test_start,
        test_end=args.test_end,
        model_type=args.model_type,
        norm_method=args.norm_method,
    )
    summary = {
        "model_type": artifact["model_type"],
        "best_iteration": artifact["best_iteration"],
        "split_summary": artifact["split_summary"],
        "valid_metrics": artifact["valid_evaluation"]["metrics"],
        "test_metrics": artifact["test_evaluation"]["metrics"],
        "test_roi": artifact["test_evaluation"]["roi"],
        "top10_features": artifact["feature_importance"][:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
