"""南関東4競馬場（大井・川崎・船橋・浦和）専用データ構築・モデル学習・統計ルックアップ生成モジュール.

kaggle_jra_2010_2025 内の南関4場データ（2010〜2025年、48,992レース）を対象とし、
地方競馬 race_id 仕様（YYYY + 場コード2桁 + MM + DD + レース番号2桁）から
正確な開催日（YYYY-MM-DD）を復元して、JRAと同一のリークゼロ88特徴量と
時系列分割（Train: 2010-2022 / Valid: 2023 / Test: 2024-2025）で専用モデルを学習する。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DATABASE_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from src.data_loader import (
    clean_string_series,
    compute_margin_seconds,
    compute_num_runners,
    enforce_standard_schema,
    parse_horse_weight_text,
    parse_sex_age,
    parse_time_to_seconds,
    read_csv_with_fallback,
    save_to_sqlite,
)
from src.feature_engineering import (
    assign_distance_bucket,
    build_features,
    save_feature_dataset,
)
from src.model_training import train_and_evaluate

NANKAN_VENUES = frozenset({"大井", "川崎", "船橋", "浦和"})
NANKAN_VENUE_TURN = {
    "大井": "右",
    "川崎": "左",
    "船橋": "左",
    "浦和": "左",
}

NANKAN_DB_PATH = DATABASE_DIR / "nankan_racing.sqlite3"
NANKAN_FEATURES_PATH = PROCESSED_DATA_DIR / "nankan_features_dataset.parquet"
NANKAN_FEATURE_META_PATH = PROCESSED_DATA_DIR / "nankan_feature_metadata.json"
NANKAN_MODEL_PATH = MODELS_DIR / "lgbm_nankan_model.joblib"
NANKAN_EVAL_REPORT_PATH = OUTPUTS_DIR / "nankan_model_evaluation_report.json"
NANKAN_REF_STATS_PATH = MODELS_DIR / "nankan_reference_stats.joblib"


def load_nankan4_raw_data(
    raw_dir: Path | None = None,
    start_year: int = 2010,
    end_year: int = 2025,
) -> pd.DataFrame:
    """南関東4競馬場（大井・川崎・船橋・浦和）の過去成績を読み込み統一スキーマで返す."""
    base_dir = raw_dir or (RAW_DATA_DIR / "kaggle_jra_2010_2025")
    races_path = base_dir / "keiba_races.csv"
    results_path = base_dir / "keiba_results.csv"

    races = read_csv_with_fallback(races_path, low_memory=False)
    races["venue"] = clean_string_series(races["venue"])
    races = races[races["venue"].isin(NANKAN_VENUES)].copy()
    races["race_id"] = races["race_id"].astype(str).str.strip()

    # 地方競馬 race_id: YYYY(0:4) + 場コード(4:6) + MM(6:8) + DD(8:10) + R(10:12)
    inferred_date = (
        races["race_id"].str.slice(0, 4)
        + "-"
        + races["race_id"].str.slice(6, 8)
        + "-"
        + races["race_id"].str.slice(8, 10)
    )
    parsed_dt = pd.to_datetime(inferred_date, format="%Y-%m-%d", errors="coerce")
    races["race_date"] = inferred_date.where(parsed_dt.notna(), np.nan)

    years = pd.to_numeric(races["race_id"].str.slice(0, 4), errors="coerce")
    races = races[(years >= start_year) & (years <= end_year)].copy()
    valid_ids = set(races["race_id"])

    # カンマ入りオッズによる19列壊れ行を安全にスキップして読み込み
    results = read_csv_with_fallback(results_path, low_memory=False, on_bad_lines="skip")
    results["race_id"] = results["race_id"].astype(str).str.strip()
    results = results[results["race_id"].isin(valid_ids)].copy()

    merged = results.merge(races, on="race_id", how="inner")

    sex, age = parse_sex_age(merged["sex_age"])
    horse_weight, horse_weight_diff = parse_horse_weight_text(merged["horse_weight"])

    rank_clean = clean_string_series(merged["rank"])
    finish_position = pd.to_numeric(rank_clean, errors="coerce")
    finish_note = rank_clean.where(finish_position.isna(), np.nan)

    surface_map = {"ダ": "ダート", "ダート": "ダート", "芝": "芝"}
    surface = clean_string_series(merged["course_type"]).map(surface_map).fillna("ダート")

    turn = clean_string_series(merged["turn"]).fillna(merged["venue"].map(NANKAN_VENUE_TURN))

    df = pd.DataFrame(
        {
            "race_id": merged["race_id"],
            "race_date": merged["race_date"],
            "venue": merged["venue"],
            "race_number": merged["race_number"],
            "race_name": merged["race_name"],
            "surface": surface,
            "distance": merged["distance"],
            "turn_direction": turn,
            "track_condition": merged["track_condition"],
            "weather": merged["weather"],
            "horse_id": merged["horse_id"],
            "horse_name": merged["horse_name"],
            "bracket_number": merged["frame"],
            "horse_number": merged["number"],
            "sex": sex,
            "age": age,
            "jockey_id": merged["jockey_id"],
            "jockey_name": merged["jockey_name"],
            "trainer_id": np.nan,
            "trainer_name": merged["trainer"],
            "weight_carried": merged["weight"],
            "horse_weight": horse_weight,
            "horse_weight_diff": horse_weight_diff,
            "win_odds": merged["odds"],
            "popularity": merged["popularity"],
            "finish_position": finish_position,
            "finish_note": finish_note,
            "finish_time_sec": parse_time_to_seconds(merged["time"]),
            "margin_text": merged["margin"],
            "last_3f_sec": merged["last_3f"],
            "corner_positions": merged["passing"],
        }
    )
    df["num_runners"] = compute_num_runners(df)
    df["margin_sec"] = compute_margin_seconds(df)
    df = enforce_standard_schema(df, "kaggle_nankan4_2010_2025")
    df = df.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    return df


def build_nankan_reference_stats(df: pd.DataFrame) -> dict[str, Any]:
    """未知レース推論時にオフライン参照するための基準タイム・騎手/調教師成績ルックアップを構築する."""
    valid = df[df["finish_position"].notna()].copy()
    valid["distance_bucket"] = assign_distance_bucket(valid["distance"])
    valid["_win"] = (valid["finish_position"] == 1).astype(int)
    valid["_top3"] = (valid["finish_position"] <= 3).astype(int)

    # 1. 条件別基準タイム (mean, std)
    def _time_table(cols: list[str], min_n: int = 10) -> dict[tuple[Any, ...], tuple[float, float]]:
        sub = valid.dropna(subset=["finish_time_sec"] + cols)
        agg = sub.groupby(cols)["finish_time_sec"].agg(["count", "mean", "std"]).reset_index()
        agg = agg[agg["count"] >= min_n]
        out: dict[tuple[Any, ...], tuple[float, float]] = {}
        for _, r in agg.iterrows():
            key = tuple(int(r[c]) if c == "distance" else str(r[c]) for c in cols)
            sd = max(float(r["std"]) if pd.notna(r["std"]) else 1.0, 0.5)
            out[key] = (float(r["mean"]), sd)
        return out

    time_exact = _time_table(["venue", "surface", "distance", "track_condition"], min_n=10)
    time_fallback = _time_table(["surface", "distance", "track_condition"], min_n=10)
    time_vd = _time_table(["venue", "surface", "distance"], min_n=10)

    # 2. 騎手成績 (全体・場別・距離別)
    def _rate_table(cols: list[str]) -> dict[Any, dict[str, float]]:
        sub = valid.dropna(subset=cols)
        agg = sub.groupby(cols).agg(runs=("_win", "count"), wins=("_win", "sum"), top3=("_top3", "sum")).reset_index()
        out: dict[Any, dict[str, float]] = {}
        for _, r in agg.iterrows():
            key = str(r[cols[0]]) if len(cols) == 1 else tuple(str(r[c]) for c in cols)
            runs = float(r["runs"])
            out[key] = {
                "runs": runs,
                "win_rate": float(r["wins"] / runs) if runs > 0 else np.nan,
                "top3_rate": float(r["top3"] / runs) if runs > 0 else np.nan,
            }
        return out

    jockey_all = _rate_table(["jockey_name"])
    jockey_venue = _rate_table(["jockey_name", "venue"])
    jockey_dist = _rate_table(["jockey_name", "distance_bucket"])
    trainer_all = _rate_table(["trainer_name"])

    # 騎手・調教師の3文字略称 (例: '達城龍' -> '達城龍次') を出走数最大の候補に紐づけるマップ
    def _build_prefix_map(rate_dict: dict[str, dict[str, float]]) -> dict[str, str]:
        best: dict[str, tuple[float, str]] = {}
        for full_name, st_dict in rate_dict.items():
            clean = full_name.replace(" ", "").replace("　", "")
            runs = st_dict["runs"]
            for length in (2, 3, 4, len(clean)):
                pref = clean[:length]
                if pref not in best or runs > best[pref][0]:
                    best[pref] = (runs, full_name)
        return {k: v[1] for k, v in best.items()}

    return {
        "as_of_date": str(valid["race_date"].max()),
        "source_rows": int(len(valid)),
        "time_exact": time_exact,
        "time_fallback": time_fallback,
        "time_vd": time_vd,
        "jockey_all": jockey_all,
        "jockey_venue": jockey_venue,
        "jockey_dist": jockey_dist,
        "trainer_all": trainer_all,
        "jockey_prefix_map": _build_prefix_map(jockey_all),
        "trainer_prefix_map": _build_prefix_map(trainer_all),
    }


def load_nankan_model_and_stats() -> tuple[dict[str, Any], dict[str, Any]]:
    """保存済みの南関専用モデルと統計ルックアップを読み込む."""
    if not NANKAN_MODEL_PATH.exists() or not NANKAN_REF_STATS_PATH.exists():
        raise FileNotFoundError(
            f"南関専用モデルまたは統計ファイルが未構築です: {NANKAN_MODEL_PATH}"
        )
    return joblib.load(NANKAN_MODEL_PATH), joblib.load(NANKAN_REF_STATS_PATH)


def build_and_train_nankan_pipeline() -> dict[str, Any]:
    """南関4場データの統合・特徴量生成・モデル学習・時系列検証・ルックアップ保存を一括実行する."""
    ensure_directories()
    print("[1/4] 南関4場（大井・川崎・船橋・浦和）2010-2025 データを読み込み中...")
    raw_df = load_nankan4_raw_data(start_year=2010, end_year=2025)
    save_to_sqlite(raw_df, db_path=NANKAN_DB_PATH, table_name="race_entries")
    print(f"  -> {len(raw_df):,} 行 / {raw_df['race_id'].nunique():,} レース ({raw_df['race_date'].min()} 〜 {raw_df['race_date'].max()})")

    print(f"[2/4] リークゼロ特徴量（基本88＋レース内相対28＝116特徴量）を計算中...")
    feat_df = build_features(raw_df, exclude_obstacles=True, exclude_scratched=True)
    save_feature_dataset(feat_df, parquet_path=NANKAN_FEATURES_PATH, meta_path=NANKAN_FEATURE_META_PATH)
    print(f"  -> 特徴量保存完了: {len(feat_df):,} 行")

    print("[3/4] 未知レース推論用の基準タイム・騎手/調教師統計ルックアップを生成中...")
    ref_stats = build_nankan_reference_stats(raw_df)
    joblib.dump(ref_stats, NANKAN_REF_STATS_PATH)
    print(f"  -> 基準タイム条件数={len(ref_stats['time_exact'])}, 騎手数={len(ref_stats['jockey_all'])}, 調教師数={len(ref_stats['trainer_all'])}")

    print("[4/4] 南関専用 LightGBM モデルを時系列分割で学習・検証中...")
    artifact = train_and_evaluate(
        feat_df,
        train_start="2010-01-01",
        train_end="2022-12-31",
        valid_start="2023-01-01",
        valid_end="2023-12-31",
        test_start="2024-01-01",
        test_end="2025-12-31",
        model_type="binary",
        norm_method="proportional",
        model_save_path=NANKAN_MODEL_PATH,
        eval_save_path=NANKAN_EVAL_REPORT_PATH,
    )
    return artifact


if __name__ == "__main__":
    art = build_and_train_nankan_pipeline()
    summary = {
        "best_iteration": art["best_iteration"],
        "split_summary": art["split_summary"],
        "valid_metrics_2023": art["valid_evaluation"]["metrics"],
        "test_metrics_2024_2025": art["test_evaluation"]["metrics"],
        "test_roi_2024_2025": art["test_evaluation"]["roi"],
        "top10_features": art["feature_importance"][:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
