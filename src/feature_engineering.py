"""STEP 4: リークゼロ特徴量エンジニアリングモジュール.

以下 A〜F の全カテゴリ特徴量を、予測対象レースより前の情報のみを用いて計算する：
- A. 馬の能力（直近3/5走の平均着順・着差・上がり3F、直近走破タイム、最高成績、近走傾向）
- B. スピード能力（競馬場・距離・芝ダート・馬場状態別の過去基準タイムに基づく補正タイム・スピード指数、上がり3F順位）
- C. コース・距離適性（距離区分・芝ダート・競馬場・左右回り・馬場状態別の過去成績）
- D. 脚質・展開（race_pace.py により過去通過順位から脚質推定・逃げ/先行頭数・想定ペース・相性）
- E. 馬体重・コンディション（今回馬体重、増減、増減率、過去平均体重差、前走からの日数）
- F. 騎手・調教師（開催日単位の厳密な過去累積による騎手勝率/複勝率・競馬場別・距離別、調教師成績、騎手×馬相性）

データリーク防止:
- 当該レースの着順・タイム・着差・上がり3F・通過順位・確定単勝オッズ・人気は特徴量リストに一切含めない。
- 集団集計（騎手・調教師・基準タイム）はすべて「開催日 < 予測対象日」のみを用いる日次シフト累積で算出する。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEFAULT_DB_PATH,
    LEAKAGE_FORBIDDEN_COLUMNS,
    PROCESSED_DATA_DIR,
    VENUE_TURN_DIRECTION,
    ensure_directories,
)
from src.data_loader import load_from_sqlite
from src.data_validator import clean_and_filter_races
from src.race_pace import add_running_style_and_pace_features

DEFAULT_FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "features_dataset.parquet"
DEFAULT_FEATURE_META_PATH = PROCESSED_DATA_DIR / "feature_metadata.json"

# 学習用カテゴリ特徴量
CATEGORICAL_FEATURE_COLUMNS: list[str] = [
    "venue",
    "surface",
    "effective_turn",
    "track_condition",
    "weather",
    "sex",
    "distance_bucket",
    "running_style",
    "expected_pace",
]

# 学習用数値特徴量
NUMERIC_FEATURE_COLUMNS: list[str] = [
    # 基本事前情報
    "distance",
    "num_runners",
    "bracket_number",
    "horse_number",
    "horse_number_ratio",
    "age",
    "weight_carried",
    "weight_carried_diff_from_prev",
    "distance_change_from_prev",
    # A. 馬の能力
    "horse_prev_races_count",
    "horse_last1_finish_pos",
    "horse_last3_avg_finish_pos",
    "horse_last5_avg_finish_pos",
    "horse_last3_avg_finish_pct",
    "horse_last5_avg_finish_pct",
    "horse_last1_margin_sec",
    "horse_last3_avg_margin_sec",
    "horse_last5_avg_margin_sec",
    "horse_last1_time_sec",
    "horse_last3_avg_last3f",
    "horse_last5_avg_last3f",
    "horse_best_finish_pos",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_recent_trend_pos",
    "horse_recent_trend_margin",
    # B. スピード能力
    "horse_last1_speed_index",
    "horse_last3_avg_speed_index",
    "horse_last5_avg_speed_index",
    "horse_best_speed_index",
    "horse_last3_avg_time_diff_vs_std",
    "horse_same_venue_dist_avg_time_diff",
    "horse_last1_last3f_rank",
    "horse_last3_avg_last3f_rank",
    "horse_last5_avg_last3f_rank",
    # C. コース・距離適性
    "horse_dist_bucket_runs",
    "horse_dist_bucket_win_rate",
    "horse_dist_bucket_top3_rate",
    "horse_surface_runs",
    "horse_surface_win_rate",
    "horse_surface_top3_rate",
    "horse_venue_runs",
    "horse_venue_win_rate",
    "horse_venue_top3_rate",
    "horse_turn_runs",
    "horse_turn_win_rate",
    "horse_turn_top3_rate",
    "horse_track_cond_runs",
    "horse_track_cond_win_rate",
    "horse_track_cond_top3_rate",
    # D. 脚質・展開
    "horse_past_early_pos_ratio",
    "horse_past_late_pos_ratio",
    "horse_past_front2_rate",
    "race_nige_count",
    "race_senko_count",
    "race_front_runner_ratio",
    "expected_pace_score",
    "pace_style_compatibility",
    # E. 馬体重・コンディション
    "horse_weight",
    "horse_weight_diff",
    "horse_weight_diff_rate",
    "horse_weight_diff_from_avg",
    "days_since_last_race",
    "is_long_layoff",
    # F. 騎手・調教師
    "jockey_past_runs",
    "jockey_past_win_rate",
    "jockey_past_top3_rate",
    "jockey_venue_runs",
    "jockey_venue_win_rate",
    "jockey_venue_top3_rate",
    "jockey_dist_runs",
    "jockey_dist_win_rate",
    "jockey_dist_top3_rate",
    "trainer_past_runs",
    "trainer_past_win_rate",
    "trainer_past_top3_rate",
    "jockey_horse_past_runs",
    "jockey_horse_past_win_rate",
    "jockey_horse_past_top3_rate",
    # G. レース内相対評価（事前特徴量のみから算出するメンバー内偏差値・トップ差・相対順位）
    "rel_z_horse_last3_avg_finish_pct",
    "rel_z_horse_last5_avg_finish_pct",
    "rel_z_horse_last1_finish_pos",
    "rel_z_horse_last3_avg_margin_sec",
    "rel_z_horse_last5_avg_margin_sec",
    "rel_z_horse_last3_avg_speed_index",
    "rel_z_horse_last5_avg_speed_index",
    "rel_z_horse_best_speed_index",
    "rel_z_horse_last3_avg_last3f_rank",
    "rel_z_horse_win_rate",
    "rel_z_horse_top3_rate",
    "rel_z_jockey_venue_top3_rate",
    "rel_z_jockey_past_win_rate",
    "rel_z_trainer_past_win_rate",
    "rel_z_horse_past_early_pos_ratio",
    "rel_z_horse_last1_speed_index",
    "rel_diffbest_horse_last3_avg_finish_pct",
    "rel_rank_horse_last3_avg_finish_pct",
    "rel_diffbest_horse_last3_avg_margin_sec",
    "rel_rank_horse_last3_avg_margin_sec",
    "rel_diffbest_horse_last3_avg_speed_index",
    "rel_rank_horse_last3_avg_speed_index",
    "rel_diffbest_horse_last5_avg_speed_index",
    "rel_rank_horse_last5_avg_speed_index",
    "rel_diffbest_jockey_venue_top3_rate",
    "rel_rank_jockey_venue_top3_rate",
    "rel_diffbest_horse_top3_rate",
    "rel_rank_horse_top3_rate",
]

# レース内相対特徴量の定義（すべて事前特徴量のみ参照: (列名, 値が大きいほど有利か)）
RACE_RELATIVE_Z_SPECS: list[tuple[str, bool]] = [
    ("horse_last3_avg_finish_pct", False),
    ("horse_last5_avg_finish_pct", False),
    ("horse_last1_finish_pos", False),
    ("horse_last3_avg_margin_sec", False),
    ("horse_last5_avg_margin_sec", False),
    ("horse_last3_avg_speed_index", True),
    ("horse_last5_avg_speed_index", True),
    ("horse_best_speed_index", True),
    ("horse_last3_avg_last3f_rank", False),
    ("horse_win_rate", True),
    ("horse_top3_rate", True),
    ("jockey_venue_top3_rate", True),
    ("jockey_past_win_rate", True),
    ("trainer_past_win_rate", True),
    ("horse_past_early_pos_ratio", False),
    ("horse_last1_speed_index", True),
]

RACE_RELATIVE_TOP_SPECS: list[tuple[str, bool]] = [
    ("horse_last3_avg_finish_pct", False),
    ("horse_last3_avg_margin_sec", False),
    ("horse_last3_avg_speed_index", True),
    ("horse_last5_avg_speed_index", True),
    ("jockey_venue_top3_rate", True),
    ("horse_top3_rate", True),
]

ALL_FEATURE_COLUMNS: list[str] = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS

# SHAP・GUI表示用の日本語ラベル辞書
FEATURE_LABELS_JA: dict[str, str] = {
    "venue": "競馬場",
    "surface": "芝・ダート",
    "effective_turn": "回り方向",
    "track_condition": "馬場状態",
    "weather": "天候",
    "sex": "性別",
    "distance_bucket": "距離区分",
    "running_style": "推定脚質",
    "expected_pace": "想定ペース",
    "distance": "距離(m)",
    "num_runners": "出走頭数",
    "bracket_number": "枠番",
    "horse_number": "馬番",
    "horse_number_ratio": "相対馬番位置",
    "age": "馬齢",
    "weight_carried": "斤量",
    "weight_carried_diff_from_prev": "前走からの斤量増減",
    "distance_change_from_prev": "前走からの距離増減",
    "horse_prev_races_count": "過去出走回数",
    "horse_last1_finish_pos": "前走着順",
    "horse_last3_avg_finish_pos": "直近3走平均着順",
    "horse_last5_avg_finish_pos": "直近5走平均着順",
    "horse_last3_avg_finish_pct": "直近3走相対着順率",
    "horse_last5_avg_finish_pct": "直近5走相対着順率",
    "horse_last1_margin_sec": "前走着差(秒)",
    "horse_last3_avg_margin_sec": "直近3走平均着差(秒)",
    "horse_last5_avg_margin_sec": "直近5走平均着差(秒)",
    "horse_last1_time_sec": "前走走破タイム(秒)",
    "horse_last3_avg_last3f": "直近3走平均上がり3F",
    "horse_last5_avg_last3f": "直近5走平均上がり3F",
    "horse_best_finish_pos": "過去最高着順",
    "horse_win_rate": "過去勝率",
    "horse_top3_rate": "過去複勝率",
    "horse_recent_trend_pos": "近走着順トレンド",
    "horse_recent_trend_margin": "近走着差トレンド",
    "horse_last1_speed_index": "前走補正スピード指数",
    "horse_last3_avg_speed_index": "直近3走平均補正スピード指数",
    "horse_last5_avg_speed_index": "直近5走平均補正スピード指数",
    "horse_best_speed_index": "過去最高補正スピード指数",
    "horse_last3_avg_time_diff_vs_std": "直近3走馬場考慮タイム差",
    "horse_same_venue_dist_avg_time_diff": "同場・同距離タイム比較",
    "horse_last1_last3f_rank": "前走上がり3F順位",
    "horse_last3_avg_last3f_rank": "直近3走平均上がり3F順位",
    "horse_last5_avg_last3f_rank": "直近5走平均上がり3F順位",
    "horse_dist_bucket_runs": "同距離区分出走数",
    "horse_dist_bucket_win_rate": "同距離区分勝率",
    "horse_dist_bucket_top3_rate": "同距離区分複勝率",
    "horse_surface_runs": "同芝ダート出走数",
    "horse_surface_win_rate": "同芝ダート勝率",
    "horse_surface_top3_rate": "同芝ダート複勝率",
    "horse_venue_runs": "同競馬場出走数",
    "horse_venue_win_rate": "同競馬場勝率",
    "horse_venue_top3_rate": "同競馬場複勝率",
    "horse_turn_runs": "同回り方向出走数",
    "horse_turn_win_rate": "同回り方向勝率",
    "horse_turn_top3_rate": "同回り方向複勝率",
    "horse_track_cond_runs": "同馬場状態出走数",
    "horse_track_cond_win_rate": "同馬場状態勝率",
    "horse_track_cond_top3_rate": "同馬場状態複勝率",
    "horse_past_early_pos_ratio": "過去前半通過位置比率",
    "horse_past_late_pos_ratio": "過去最終コーナー位置比率",
    "horse_past_front2_rate": "過去2番手以内通過率",
    "race_nige_count": "レース内逃げ馬頭数",
    "race_senko_count": "レース内先行馬頭数",
    "race_front_runner_ratio": "先行勢比率",
    "expected_pace_score": "想定ペース指数",
    "pace_style_compatibility": "脚質と想定ペースの相性",
    "horse_weight": "馬体重",
    "horse_weight_diff": "馬体重増減",
    "horse_weight_diff_rate": "馬体重増減率",
    "horse_weight_diff_from_avg": "過去平均馬体重との差",
    "days_since_last_race": "前走からの日数",
    "is_long_layoff": "長期休養明け(90日以上)",
    "jockey_past_runs": "騎手過去騎乗数",
    "jockey_past_win_rate": "騎手過去勝率",
    "jockey_past_top3_rate": "騎手過去複勝率",
    "jockey_venue_runs": "騎手競馬場別騎乗数",
    "jockey_venue_win_rate": "騎手競馬場別勝率",
    "jockey_venue_top3_rate": "騎手競馬場別複勝率",
    "jockey_dist_runs": "騎手距離別騎乗数",
    "jockey_dist_win_rate": "騎手距離別勝率",
    "jockey_dist_top3_rate": "騎手距離別複勝率",
    "trainer_past_runs": "調教師過去出走数",
    "trainer_past_win_rate": "調教師過去勝率",
    "trainer_past_top3_rate": "調教師過去複勝率",
    "jockey_horse_past_runs": "騎手×馬過去コンビ数",
    "jockey_horse_past_win_rate": "騎手×馬過去勝率",
    "jockey_horse_past_top3_rate": "騎手×馬過去複勝率",
    # G. レース内相対評価
    "rel_z_horse_last3_avg_finish_pct": "直近3走相対着順（メンバー内偏差）",
    "rel_z_horse_last5_avg_finish_pct": "直近5走相対着順（メンバー内偏差）",
    "rel_z_horse_last1_finish_pos": "前走着順（メンバー内偏差）",
    "rel_z_horse_last3_avg_margin_sec": "直近3走着差（メンバー内偏差）",
    "rel_z_horse_last5_avg_margin_sec": "直近5走着差（メンバー内偏差）",
    "rel_z_horse_last3_avg_speed_index": "直近3走スピード指数（メンバー内偏差）",
    "rel_z_horse_last5_avg_speed_index": "直近5走スピード指数（メンバー内偏差）",
    "rel_z_horse_best_speed_index": "最高スピード指数（メンバー内偏差）",
    "rel_z_horse_last3_avg_last3f_rank": "直近3走上がり順位（メンバー内偏差）",
    "rel_z_horse_win_rate": "過去勝率（メンバー内偏差）",
    "rel_z_horse_top3_rate": "過去複勝率（メンバー内偏差）",
    "rel_z_jockey_venue_top3_rate": "騎手場別複勝率（メンバー内偏差）",
    "rel_z_jockey_past_win_rate": "騎手勝率（メンバー内偏差）",
    "rel_z_trainer_past_win_rate": "調教師勝率（メンバー内偏差）",
    "rel_z_horse_past_early_pos_ratio": "先行力（メンバー内偏差）",
    "rel_z_horse_last1_speed_index": "前走スピード指数（メンバー内偏差）",
    "rel_diffbest_horse_last3_avg_finish_pct": "直近3走着順率（メンバー最上位差）",
    "rel_rank_horse_last3_avg_finish_pct": "直近3走着順率（メンバー内順位比）",
    "rel_diffbest_horse_last3_avg_margin_sec": "直近3走着差（メンバー最上位差）",
    "rel_rank_horse_last3_avg_margin_sec": "直近3走着差（メンバー内順位比）",
    "rel_diffbest_horse_last3_avg_speed_index": "直近3走スピード指数（メンバー最上位差）",
    "rel_rank_horse_last3_avg_speed_index": "直近3走スピード指数（メンバー内順位比）",
    "rel_diffbest_horse_last5_avg_speed_index": "直近5走スピード指数（メンバー最上位差）",
    "rel_rank_horse_last5_avg_speed_index": "直近5走スピード指数（メンバー内順位比）",
    "rel_diffbest_jockey_venue_top3_rate": "騎手場別複勝率（メンバー最上位差）",
    "rel_rank_jockey_venue_top3_rate": "騎手場別複勝率（メンバー内順位比）",
    "rel_diffbest_horse_top3_rate": "過去複勝率（メンバー最上位差）",
    "rel_rank_horse_top3_rate": "過去複勝率（メンバー内順位比）",
}


def add_race_relative_features(df: pd.DataFrame, race_id_col: str = "race_id") -> pd.DataFrame:
    """同一レース内の事前特徴量のみからメンバー内相対評価（Z値・最上位差・順位比）を算出する.

    すべての入力列はレース確定前に既知の過去実績であるため、データリークは一切発生しない。
    """
    out = df.copy()
    race_keys = out[race_id_col]
    n_runners = pd.to_numeric(out["num_runners"], errors="coerce").clip(lower=1.0)

    for col, higher_better in RACE_RELATIVE_Z_SPECS:
        s = pd.to_numeric(out[col], errors="coerce")
        mean_v = s.groupby(race_keys, sort=False).transform("mean")
        std_v = s.groupby(race_keys, sort=False).transform("std").replace(0.0, np.nan)
        z = (s - mean_v) / std_v
        if not higher_better:
            z = -z  # 正の値ほど同レース内で優位になるよう統一
        out[f"rel_z_{col}"] = z.astype("float64")

    for col, higher_better in RACE_RELATIVE_TOP_SPECS:
        s = pd.to_numeric(out[col], errors="coerce")
        if higher_better:
            best = s.groupby(race_keys, sort=False).transform("max")
            diff_best = s - best  # 最上位=0、劣るほど負
            rk = s.groupby(race_keys, sort=False).rank(ascending=False, method="min")
        else:
            best = s.groupby(race_keys, sort=False).transform("min")
            diff_best = best - s  # 最上位=0、劣るほど負
            rk = s.groupby(race_keys, sort=False).rank(ascending=True, method="min")
        out[f"rel_diffbest_{col}"] = diff_best.astype("float64")
        out[f"rel_rank_{col}"] = (rk / n_runners).astype("float64")

    return out


def assign_distance_bucket(distance: pd.Series) -> pd.Series:
    """距離(m)を4区分（短距離/マイル/中距離/長距離）に分類する."""
    d = pd.to_numeric(distance, errors="coerce")
    result = pd.Series(np.nan, index=distance.index, dtype="object")
    result = result.mask(d <= 1400, "短距離")
    result = result.mask((d > 1400) & (d <= 1800), "マイル")
    result = result.mask((d > 1800) & (d <= 2200), "中距離")
    result = result.mask(d > 2200, "長距離")
    return result


def _compute_prior_day_rate_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    prefix: str,
    date_col: str = "race_date",
    win_col: str = "_is_win",
    top3_col: str = "_is_top3",
    valid_col: str = "_has_result",
) -> pd.DataFrame:
    """厳密に「race_date より前の開催日のみ」を集計する日次シフト累積統計（勝率・複勝率・出走数）.

    同一開催日内の別レース（例: 同日12Rの結果が1Rに漏れる）を完全に遮断する。
    """
    keys = group_cols + [date_col]
    daily = (
        df.groupby(keys, sort=True, dropna=False)
        .agg(
            _d_runs=(valid_col, "sum"),
            _d_wins=(win_col, "sum"),
            _d_top3=(top3_col, "sum"),
        )
        .reset_index()
    )
    daily = daily.sort_values(by=group_cols + [date_col], kind="mergesort")
    g = daily.groupby(group_cols, sort=False, dropna=False)
    daily[f"{prefix}_runs"] = g["_d_runs"].cumsum() - daily["_d_runs"]
    prior_wins = g["_d_wins"].cumsum() - daily["_d_wins"]
    prior_top3 = g["_d_top3"].cumsum() - daily["_d_top3"]

    runs = daily[f"{prefix}_runs"].astype("float64")
    daily[f"{prefix}_win_rate"] = np.where(runs > 0, prior_wins / runs, np.nan)
    daily[f"{prefix}_top3_rate"] = np.where(runs > 0, prior_top3 / runs, np.nan)

    keep_cols = keys + [f"{prefix}_runs", f"{prefix}_win_rate", f"{prefix}_top3_rate"]
    return daily[keep_cols]


def _compute_prior_day_time_baseline(
    df: pd.DataFrame,
    group_cols: list[str],
    prefix: str,
    min_samples: int = 10,
) -> pd.DataFrame:
    """厳密に「race_date より前の開催日のみ」から条件別基準タイム（平均・標準偏差）を算出する."""
    valid = df.loc[df["finish_time_sec"].notna(), group_cols + ["race_date", "finish_time_sec"]].copy()
    valid["_t_sq"] = valid["finish_time_sec"] ** 2
    keys = group_cols + ["race_date"]
    daily = (
        valid.groupby(keys, sort=True, dropna=False)
        .agg(
            _cnt=("finish_time_sec", "count"),
            _sum=("finish_time_sec", "sum"),
            _sum_sq=("_t_sq", "sum"),
        )
        .reset_index()
    )
    daily = daily.sort_values(by=group_cols + ["race_date"], kind="mergesort")
    g = daily.groupby(group_cols, sort=False, dropna=False)
    prior_cnt = g["_cnt"].cumsum() - daily["_cnt"]
    prior_sum = g["_sum"].cumsum() - daily["_sum"]
    prior_sum_sq = g["_sum_sq"].cumsum() - daily["_sum_sq"]

    mean = np.where(prior_cnt >= min_samples, prior_sum / np.maximum(prior_cnt, 1), np.nan)
    var = np.where(
        prior_cnt >= min_samples,
        (prior_sum_sq / np.maximum(prior_cnt, 1)) - (prior_sum / np.maximum(prior_cnt, 1)) ** 2,
        np.nan,
    )
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(np.isfinite(std), np.maximum(std, 0.5), np.nan)

    daily[f"{prefix}_mean"] = mean
    daily[f"{prefix}_std"] = std
    return daily[keys + [f"{prefix}_mean", f"{prefix}_std"]]


def _add_horse_conditional_stats(
    df: pd.DataFrame,
    horse_key_col: str,
    cond_col: str,
    prefix: str,
) -> pd.DataFrame:
    """馬×条件別の厳密な過去累積成績（出走数・勝率・複勝率）を shift(1) で算出する."""
    g = df.groupby([horse_key_col, cond_col], sort=False, dropna=False)
    runs = g["_has_result"].cumsum() - df["_has_result"]
    wins = g["_is_win"].cumsum() - df["_is_win"]
    top3 = g["_is_top3"].cumsum() - df["_is_top3"]

    df[f"{prefix}_runs"] = runs.astype("float64")
    df[f"{prefix}_win_rate"] = np.where(runs > 0, wins / np.maximum(runs, 1), np.nan)
    df[f"{prefix}_top3_rate"] = np.where(runs > 0, top3 / np.maximum(runs, 1), np.nan)
    return df


def verify_no_leakage_in_features(feature_cols: list[str]) -> None:
    """特徴量リストに未来リーク禁止カラムが混入していないか検査する."""
    forbidden = set(feature_cols) & LEAKAGE_FORBIDDEN_COLUMNS
    if forbidden:
        raise ValueError(f"データリーク禁止カラムが特徴量に含まれています: {sorted(forbidden)}")


def _fast_shifted_rolling_mean(
    df: pd.DataFrame,
    group_cols: str | list[str],
    value_col: str,
    window: int,
) -> pd.Series:
    """shift(1) 以降の直近 window 走の平均を完全ベクトル化計算する."""
    g = df.groupby(group_cols, sort=False)[value_col]
    total = np.zeros(len(df), dtype=np.float64)
    count = np.zeros(len(df), dtype=np.float64)
    for k in range(1, window + 1):
        arr = g.shift(k).to_numpy(dtype=np.float64, na_value=np.nan)
        valid = np.isfinite(arr)
        total += np.where(valid, arr, 0.0)
        count += valid.astype(np.float64)
    return pd.Series(
        np.where(count > 0, total / np.maximum(count, 1.0), np.nan),
        index=df.index,
        dtype="float64",
    )


def _fast_shifted_expanding_mean(
    df: pd.DataFrame,
    group_cols: str | list[str],
    value_col: str,
) -> pd.Series:
    """shift(1) 以降の累積平均を完全ベクトル化計算する."""
    vals = pd.to_numeric(df[value_col], errors="coerce")
    is_valid = vals.notna().astype("int64")
    filled = vals.fillna(0.0)

    tmp = pd.DataFrame({"_v": filled, "_c": is_valid}, index=df.index)
    if isinstance(group_cols, str):
        keys = df[group_cols]
    else:
        keys = [df[c] for c in group_cols]

    g = tmp.groupby(keys, sort=False, dropna=False)
    prior_sum = g["_v"].cumsum() - tmp["_v"]
    prior_cnt = g["_c"].cumsum() - tmp["_c"]
    return pd.Series(
        np.where(prior_cnt > 0, prior_sum / np.maximum(prior_cnt, 1), np.nan),
        index=df.index,
        dtype="float64",
    )


def _fast_shifted_expanding_extrema(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    mode: str,
) -> pd.Series:
    """shift(1) 以降の累積最小値/最大値を完全ベクトル化計算する."""
    s = pd.to_numeric(df[value_col], errors="coerce")
    # 欠損を含んでも直前までの最小・最大を維持するよう cummin/cummax -> ffill -> shift(1)
    if mode == "min":
        cum = s.groupby(df[group_col], sort=False).cummin()
    elif mode == "max":
        cum = s.groupby(df[group_col], sort=False).cummax()
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    filled = cum.groupby(df[group_col], sort=False).ffill()
    return filled.groupby(df[group_col], sort=False).shift(1)


def build_features(
    raw_df: pd.DataFrame,
    exclude_obstacles: bool = True,
    exclude_scratched: bool = True,
) -> pd.DataFrame:
    """統一スキーマのレースデータから、リークゼロの全特徴量および目的変数を構築する."""
    verify_no_leakage_in_features(ALL_FEATURE_COLUMNS)

    df, _ = clean_and_filter_races(
        raw_df,
        exclude_obstacles=exclude_obstacles,
        exclude_scratched=exclude_scratched,
        drop_duplicates=True,
        require_valid_date=True,
    )
    if df.empty:
        raise ValueError("特徴量計算の対象レコードが0件です。")

    # 時系列ソート（馬の過去走 shift(1) の前提）
    df = df.sort_values(
        by=["race_date", "race_id", "horse_number"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # 馬・騎手の内部キー（実IDがあれば最優先、欠損時は名称を使用）
    df["_horse_key"] = df["horse_id"].fillna(df["horse_name"])
    df["_jockey_key"] = df["jockey_id"].fillna(df["jockey_name"])
    df["_trainer_key"] = df["trainer_id"].fillna(df["trainer_name"])

    # 基本事前派生列
    df["distance_bucket"] = assign_distance_bucket(df["distance"])
    df["effective_turn"] = df["turn_direction"].fillna(df["venue"].map(VENUE_TURN_DIRECTION))
    df["horse_number_ratio"] = df["horse_number"] / df["num_runners"].clip(lower=1)

    # 目的変数・過去集計用の内部フラグ（特徴量リストには絶対に含めない）
    fp = pd.to_numeric(df["finish_position"], errors="coerce")
    df["_has_result"] = fp.notna().astype("int64")
    df["_is_win"] = (fp == 1).astype("int64")
    df["_is_top3"] = ((fp >= 1) & (fp <= 3)).astype("int64")
    df["target_win"] = np.where(fp.notna(), (fp == 1).astype("float64"), np.nan)
    df["_finish_pct"] = fp / df["num_runners"].clip(lower=1)

    # ------------------------------------------------------------------
    # B (前段): 過去基準タイムと各過去走のスピード指数・上がり3F順位を算出
    # （※当該行の値は _tmp として扱い、特徴量には必ず shift(1) 経由のみ使用）
    # ------------------------------------------------------------------
    base_exact = _compute_prior_day_time_baseline(
        df, ["venue", "surface", "distance", "track_condition"], "_base_exact", min_samples=10
    )
    base_fallback = _compute_prior_day_time_baseline(
        df, ["surface", "distance", "track_condition"], "_base_fb", min_samples=10
    )
    base_vd = _compute_prior_day_time_baseline(
        df, ["venue", "surface", "distance"], "_base_vd", min_samples=10
    )

    df = df.merge(base_exact, on=["venue", "surface", "distance", "track_condition", "race_date"], how="left")
    df = df.merge(base_fallback, on=["surface", "distance", "track_condition", "race_date"], how="left")
    df = df.merge(base_vd, on=["venue", "surface", "distance", "race_date"], how="left")

    std_mean = df["_base_exact_mean"].fillna(df["_base_fb_mean"])
    std_sd = df["_base_exact_std"].fillna(df["_base_fb_std"])

    # 馬場状態・競馬場・距離を考慮した補正タイム差（負ほど速い）と偏差値型スピード指数（高いほど速い）
    df["_tmp_time_diff_vs_std"] = df["finish_time_sec"] - std_mean
    df["_tmp_speed_index"] = 50.0 - 10.0 * (df["finish_time_sec"] - std_mean) / std_sd
    df["_tmp_vd_time_diff"] = df["finish_time_sec"] - df["_base_vd_mean"]

    # 過去各レース内の上がり3F順位（速い方が1位）
    df["_tmp_last3f_rank"] = df.groupby("race_id", sort=False)["last_3f_sec"].rank(
        method="min", ascending=True
    )

    # ------------------------------------------------------------------
    # A & B & E (馬単位の過去走集計: すべて shift(1) で厳密リーク防止・完全ベクトル化)
    # ------------------------------------------------------------------
    g_horse = df.groupby("_horse_key", sort=False)

    df["horse_prev_races_count"] = g_horse.cumcount().astype("float64")
    df["horse_last1_finish_pos"] = g_horse["finish_position"].shift(1)
    df["horse_last3_avg_finish_pos"] = _fast_shifted_rolling_mean(df, "_horse_key", "finish_position", 3)
    df["horse_last5_avg_finish_pos"] = _fast_shifted_rolling_mean(df, "_horse_key", "finish_position", 5)
    df["horse_last3_avg_finish_pct"] = _fast_shifted_rolling_mean(df, "_horse_key", "_finish_pct", 3)
    df["horse_last5_avg_finish_pct"] = _fast_shifted_rolling_mean(df, "_horse_key", "_finish_pct", 5)
    df["horse_last1_margin_sec"] = g_horse["margin_sec"].shift(1)
    df["horse_last3_avg_margin_sec"] = _fast_shifted_rolling_mean(df, "_horse_key", "margin_sec", 3)
    df["horse_last5_avg_margin_sec"] = _fast_shifted_rolling_mean(df, "_horse_key", "margin_sec", 5)
    df["horse_last1_time_sec"] = g_horse["finish_time_sec"].shift(1)
    df["horse_last3_avg_last3f"] = _fast_shifted_rolling_mean(df, "_horse_key", "last_3f_sec", 3)
    df["horse_last5_avg_last3f"] = _fast_shifted_rolling_mean(df, "_horse_key", "last_3f_sec", 5)
    df["horse_best_finish_pos"] = _fast_shifted_expanding_extrema(df, "_horse_key", "finish_position", "min")

    prior_h_runs = g_horse["_has_result"].cumsum() - df["_has_result"]
    prior_h_wins = g_horse["_is_win"].cumsum() - df["_is_win"]
    prior_h_top3 = g_horse["_is_top3"].cumsum() - df["_is_top3"]
    df["horse_win_rate"] = np.where(prior_h_runs > 0, prior_h_wins / np.maximum(prior_h_runs, 1), np.nan)
    df["horse_top3_rate"] = np.where(prior_h_runs > 0, prior_h_top3 / np.maximum(prior_h_runs, 1), np.nan)

    # 近走成績の改善・悪化傾向（負なら直近が改善、正なら悪化）
    df["horse_recent_trend_pos"] = df["horse_last1_finish_pos"] - df["horse_last3_avg_finish_pos"]
    df["horse_recent_trend_margin"] = df["horse_last1_margin_sec"] - df["horse_last3_avg_margin_sec"]

    # B. スピード能力（過去走のスピード指数・タイム差・上がり順位）
    df["horse_last1_speed_index"] = g_horse["_tmp_speed_index"].shift(1)
    df["horse_last3_avg_speed_index"] = _fast_shifted_rolling_mean(df, "_horse_key", "_tmp_speed_index", 3)
    df["horse_last5_avg_speed_index"] = _fast_shifted_rolling_mean(df, "_horse_key", "_tmp_speed_index", 5)
    df["horse_best_speed_index"] = _fast_shifted_expanding_extrema(df, "_horse_key", "_tmp_speed_index", "max")
    df["horse_last3_avg_time_diff_vs_std"] = _fast_shifted_rolling_mean(df, "_horse_key", "_tmp_time_diff_vs_std", 3)
    df["horse_last1_last3f_rank"] = g_horse["_tmp_last3f_rank"].shift(1)
    df["horse_last3_avg_last3f_rank"] = _fast_shifted_rolling_mean(df, "_horse_key", "_tmp_last3f_rank", 3)
    df["horse_last5_avg_last3f_rank"] = _fast_shifted_rolling_mean(df, "_horse_key", "_tmp_last3f_rank", 5)

    # 同競馬場・同芝ダート・同距離での過去平均タイム比較（shift(1)）
    df["horse_same_venue_dist_avg_time_diff"] = _fast_shifted_expanding_mean(
        df, ["_horse_key", "venue", "surface", "distance"], "_tmp_vd_time_diff"
    )

    # 前走からの斤量・距離変化
    df["weight_carried_diff_from_prev"] = df["weight_carried"] - g_horse["weight_carried"].shift(1)
    df["distance_change_from_prev"] = df["distance"] - g_horse["distance"].shift(1)

    # E. 馬体重・コンディション
    prev_weight_implied = df["horse_weight"] - df["horse_weight_diff"]
    df["horse_weight_diff_rate"] = np.where(
        (prev_weight_implied > 0) & df["horse_weight_diff"].notna(),
        df["horse_weight_diff"] / prev_weight_implied,
        np.nan,
    )
    past_avg_weight = _fast_shifted_expanding_mean(df, "_horse_key", "horse_weight")
    df["horse_weight_diff_from_avg"] = df["horse_weight"] - past_avg_weight

    race_dt = pd.to_datetime(df["race_date"], format="%Y-%m-%d")
    prev_dt = race_dt.groupby(df["_horse_key"], sort=False).shift(1)
    df["days_since_last_race"] = (race_dt - prev_dt).dt.days.astype("float64")
    df["is_long_layoff"] = np.where(
        df["days_since_last_race"].notna(),
        (df["days_since_last_race"] >= 90.0).astype("float64"),
        np.nan,
    )

    # ------------------------------------------------------------------
    # C. コース・距離適性（すべて shift(1) による過去累積）
    # ------------------------------------------------------------------
    df = _add_horse_conditional_stats(df, "_horse_key", "distance_bucket", "horse_dist_bucket")
    df = _add_horse_conditional_stats(df, "_horse_key", "surface", "horse_surface")
    df = _add_horse_conditional_stats(df, "_horse_key", "venue", "horse_venue")
    df = _add_horse_conditional_stats(df, "_horse_key", "effective_turn", "horse_turn")
    df = _add_horse_conditional_stats(df, "_horse_key", "track_condition", "horse_track_cond")

    # ------------------------------------------------------------------
    # D. 脚質・展開（race_pace.py）
    # ------------------------------------------------------------------
    df = add_running_style_and_pace_features(df, horse_key_col="_horse_key")

    # ------------------------------------------------------------------
    # F. 騎手・調教師（厳密な前日以前累積 & 騎手×馬コンビ過去成績）
    # ------------------------------------------------------------------
    jockey_all = _compute_prior_day_rate_stats(df, ["_jockey_key"], "jockey_past")
    jockey_venue = _compute_prior_day_rate_stats(df, ["_jockey_key", "venue"], "jockey_venue")
    jockey_dist = _compute_prior_day_rate_stats(df, ["_jockey_key", "distance_bucket"], "jockey_dist")
    trainer_all = _compute_prior_day_rate_stats(df, ["_trainer_key"], "trainer_past")

    df = df.merge(jockey_all, on=["_jockey_key", "race_date"], how="left")
    df = df.merge(jockey_venue, on=["_jockey_key", "venue", "race_date"], how="left")
    df = df.merge(jockey_dist, on=["_jockey_key", "distance_bucket", "race_date"], how="left")
    df = df.merge(trainer_all, on=["_trainer_key", "race_date"], how="left")

    df = _add_horse_conditional_stats(df, "_horse_key", "_jockey_key", "jockey_horse_past")

    # ------------------------------------------------------------------
    # G. レース内相対評価（メンバー構成を考慮したZ値・最上位差・順位比）
    # ------------------------------------------------------------------
    df = add_race_relative_features(df, race_id_col="race_id")

    # 内部作業列を完全削除
    temp_cols = [c for c in df.columns if c.startswith("_")]
    df = df.drop(columns=temp_cols)

    return df


def save_feature_dataset(
    df: pd.DataFrame,
    parquet_path: Path = DEFAULT_FEATURES_PARQUET_PATH,
    meta_path: Path = DEFAULT_FEATURE_META_PATH,
) -> Path:
    """特徴量データセットをParquet形式、メタ情報をJSON形式で保存する."""
    ensure_directories()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)

    meta: dict[str, Any] = {
        "row_count": int(len(df)),
        "race_count": int(df["race_id"].nunique()),
        "date_min": str(df["race_date"].min()),
        "date_max": str(df["race_date"].max()),
        "numeric_features": NUMERIC_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
        "total_features": len(ALL_FEATURE_COLUMNS),
        "feature_missing_rates": {
            col: round(float(df[col].isna().mean()), 4) for col in ALL_FEATURE_COLUMNS
        },
        "running_style_distribution": {
            str(k): int(v) for k, v in df["running_style"].value_counts(dropna=False).items()
        },
        "expected_pace_distribution": {
            str(k): int(v)
            for k, v in df.drop_duplicates("race_id")["expected_pace"].value_counts(dropna=False).items()
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return parquet_path


def load_feature_dataset(parquet_path: Path = DEFAULT_FEATURES_PARQUET_PATH) -> pd.DataFrame:
    """保存済みの特徴量Parquetファイルを読み込む."""
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"特徴量データセットが見つかりません: {parquet_path}。先に特徴量生成を実行してください。"
        )
    return pd.read_parquet(parquet_path)


if __name__ == "__main__":
    print("SQLiteからレースデータを読み込み中...")
    raw = load_from_sqlite(DEFAULT_DB_PATH)
    print(f"読み込み完了: {len(raw):,} 行。特徴量を計算中...")
    feat_df = build_features(raw, exclude_obstacles=True, exclude_scratched=True)
    out_path = save_feature_dataset(feat_df)
    meta = json.loads(DEFAULT_FEATURE_META_PATH.read_text(encoding="utf-8"))
    print(f"保存完了: {out_path} ({len(feat_df):,} 行, {len(ALL_FEATURE_COLUMNS)} 特徴量)")
    print(json.dumps(
        {
            "row_count": meta["row_count"],
            "race_count": meta["race_count"],
            "date_min": meta["date_min"],
            "date_max": meta["date_max"],
            "total_features": meta["total_features"],
            "running_style_distribution": meta["running_style_distribution"],
            "expected_pace_distribution": meta["expected_pace_distribution"],
        },
        ensure_ascii=False,
        indent=2,
    ))
