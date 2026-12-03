"""STEP 3: レースデータの欠損・重複・異常値チェックおよび学習用フィルタリングモジュール.

架空値による補完は一切行わず、実データの品質・異常値・重複を定量レポート化する。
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

from config.settings import DEFAULT_DB_PATH, OUTPUTS_DIR, ensure_directories
from src.data_loader import SCRATCHED_NOTES, load_from_sqlite

DEFAULT_VALIDATION_REPORT_PATH = OUTPUTS_DIR / "data_validation_report.json"


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """列ごとの欠損件数・欠損率・非欠損件数をまとめたDataFrameを返す."""
    total = len(df)
    rows = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "missing_count": missing,
                "missing_rate": round(missing / total, 6) if total > 0 else 0.0,
                "non_null_count": total - missing,
                "dtype": str(df[col].dtype),
            }
        )
    return pd.DataFrame(rows)


def check_duplicates(df: pd.DataFrame) -> dict[str, int]:
    """重複行（全列重複、レースID+馬番重複、レースID+馬ID重複）を検出する."""
    exact_dup = int(df.duplicated().sum())
    race_num_dup = (
        int(df.duplicated(subset=["race_id", "horse_number"]).sum())
        if {"race_id", "horse_number"}.issubset(df.columns)
        else 0
    )
    if {"race_id", "horse_id"}.issubset(df.columns) and df["horse_id"].notna().any():
        valid_hid = df.dropna(subset=["horse_id"])
        race_horse_dup = int(valid_hid.duplicated(subset=["race_id", "horse_id"]).sum())
    else:
        race_horse_dup = 0

    return {
        "exact_duplicate_rows": exact_dup,
        "duplicate_race_horse_number": race_num_dup,
        "duplicate_race_horse_id": race_horse_dup,
    }


def check_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """ドメイン知識に基づく異常値・整合性チェックを実行する."""
    anomalies: dict[str, Any] = {}

    # 1. 日付形式チェック
    parsed_date = pd.to_datetime(df["race_date"], format="%Y-%m-%d", errors="coerce")
    invalid_date = int((df["race_date"].notna() & parsed_date.isna()).sum())
    anomalies["invalid_race_date_format"] = invalid_date

    # 2. 数値ドメイン範囲チェック（非欠損値のみ対象）
    def _count_out_of_range(col: str, low: float | None = None, high: float | None = None) -> int:
        if col not in df.columns:
            return 0
        s = pd.to_numeric(df[col], errors="coerce")
        mask = s.notna()
        cond = pd.Series(False, index=df.index)
        if low is not None:
            cond |= s < low
        if high is not None:
            cond |= s > high
        return int((mask & cond).sum())

    anomalies["distance_out_of_range_800_4500"] = _count_out_of_range("distance", 800, 4500)
    anomalies["weight_carried_out_of_range_45_70"] = _count_out_of_range("weight_carried", 45, 70)
    anomalies["horse_weight_out_of_range_300_650"] = _count_out_of_range("horse_weight", 300, 650)
    anomalies["horse_weight_diff_abs_gt_60"] = int(
        (pd.to_numeric(df["horse_weight_diff"], errors="coerce").abs() > 60).sum()
    )
    anomalies["win_odds_lt_1"] = _count_out_of_range("win_odds", 1.0, None)
    anomalies["finish_time_out_of_range_45_400"] = _count_out_of_range("finish_time_sec", 45, 400)

    # 3. 上がり3ハロン異常（平地と障害を分けて確認：JRA障害戦は平均1Fタイムが格納される場合あり）
    is_flat = df["surface"].isin(["芝", "ダート"])
    is_obs = df["surface"] == "障害"
    last3f = pd.to_numeric(df["last_3f_sec"], errors="coerce")
    anomalies["flat_last_3f_out_of_range_30_60"] = int(
        (is_flat & last3f.notna() & ((last3f < 30.0) | (last3f > 60.0))).sum()
    )
    anomalies["obstacle_last_3f_lt_20_avg_1f_like"] = int(
        (is_obs & last3f.notna() & (last3f < 20.0)).sum()
    )

    # 4. 平均走行速度（距離 / 走破タイム）の異常チェック（平地は概ね 11〜20 m/s）
    dist = pd.to_numeric(df["distance"], errors="coerce")
    ftime = pd.to_numeric(df["finish_time_sec"], errors="coerce")
    speed = dist / ftime
    anomalies["flat_speed_mps_out_of_range_10_21"] = int(
        (is_flat & speed.notna() & ((speed < 10.0) | (speed > 21.0))).sum()
    )

    # 5. 着順・レース整合性チェック
    fp = pd.to_numeric(df["finish_position"], errors="coerce")
    runners = pd.to_numeric(df["num_runners"], errors="coerce")
    anomalies["finish_position_lt_1"] = int((fp.notna() & (fp < 1)).sum())
    anomalies["finish_position_gt_num_runners"] = int(
        (fp.notna() & runners.notna() & (fp > runners)).sum()
    )

    races_with_winner = df.groupby("race_id")["finish_position"].apply(lambda s: (s == 1).any())
    anomalies["races_without_winner"] = int((~races_with_winner).sum())

    # 6. 着順注記の内訳
    anomalies["finish_note_counts"] = {
        str(k): int(v) for k, v in df["finish_note"].dropna().value_counts().items()
    }

    return anomalies


def validate_race_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """データフレーム全体の包括的な品質検証レポートを作成する."""
    missing_df = summarize_missing_values(df)
    duplicates = check_duplicates(df)
    anomalies = check_anomalies(df)

    valid_dates = df["race_date"].dropna()
    surface_counts = {str(k): int(v) for k, v in df["surface"].value_counts(dropna=False).items()}

    findings: list[str] = []
    if duplicates["duplicate_race_horse_number"] > 0:
        findings.append(
            f"(race_id, horse_number) の重複が {duplicates['duplicate_race_horse_number']} 件あります。"
        )
    if anomalies["obstacle_last_3f_lt_20_avg_1f_like"] > 0:
        findings.append(
            f"障害レースの last_3f_sec に 20秒未満の値（平均1Fタイム表記等）が "
            f"{anomalies['obstacle_last_3f_lt_20_avg_1f_like']:,} 件含まれます。平地モデル学習時は障害レース除外を推奨します。"
        )
    if anomalies["flat_last_3f_out_of_range_30_60"] > 0:
        findings.append(
            f"平地レースで last_3f_sec が 30〜60秒の範囲外となるレコードが "
            f"{anomalies['flat_last_3f_out_of_range_30_60']} 件あります（馬場極悪・故障失速等）。"
        )
    if anomalies["races_without_winner"] > 0:
        findings.append(f"1着馬が存在しないレースが {anomalies['races_without_winner']} 件あります。")
    if int(df["trainer_id"].isna().sum()) == len(df):
        findings.append(
            "trainer_id は取得元CSVに存在しないため全件欠損です（調教師成績は trainer_name ベースで集計します）。"
        )

    return {
        "summary": {
            "row_count": int(len(df)),
            "race_count": int(df["race_id"].nunique()),
            "horse_count": int(
                df["horse_id"].dropna().nunique()
                if df["horse_id"].notna().any()
                else df["horse_name"].dropna().nunique()
            ),
            "date_min": str(valid_dates.min()) if not valid_dates.empty else None,
            "date_max": str(valid_dates.max()) if not valid_dates.empty else None,
            "surface_counts": surface_counts,
        },
        "duplicates": duplicates,
        "anomalies": anomalies,
        "missing_values": missing_df.to_dict(orient="records"),
        "findings": findings,
    }


def clean_and_filter_races(
    df: pd.DataFrame,
    exclude_obstacles: bool = True,
    exclude_scratched: bool = True,
    drop_duplicates: bool = True,
    require_valid_date: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """学習・特徴量生成向けに安全なクリーニングとフィルタを適用する（架空補完は一切しない）."""
    out = df.copy()
    stats: dict[str, int] = {"input_rows": int(len(out))}

    if drop_duplicates and {"race_id", "horse_number"}.issubset(out.columns):
        before = len(out)
        out = out.drop_duplicates(subset=["race_id", "horse_number"], keep="first")
        stats["dropped_duplicates"] = before - len(out)

    if require_valid_date:
        before = len(out)
        parsed = pd.to_datetime(out["race_date"], format="%Y-%m-%d", errors="coerce")
        out = out.loc[parsed.notna()].copy()
        stats["dropped_invalid_date"] = before - len(out)

    if exclude_obstacles:
        before = len(out)
        out = out.loc[out["surface"].isin(["芝", "ダート"])].copy()
        stats["dropped_obstacles"] = before - len(out)

    if exclude_scratched and "finish_note" in out.columns:
        before = len(out)
        out = out.loc[~out["finish_note"].isin(SCRATCHED_NOTES)].copy()
        stats["dropped_scratched"] = before - len(out)

    # 障害戦の1F表記や極端な測定エラーを除くため、明らかに非物理的なタイムのみ欠損扱いにはせず統計だけ記録
    # （実データを改ざんせず、特徴量計算側で堅牢に扱う）
    out = out.sort_values(
        by=["race_date", "race_id", "horse_number"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    stats["output_rows"] = int(len(out))
    stats["output_races"] = int(out["race_id"].nunique())
    return out, stats


def save_validation_report(
    report: dict[str, Any],
    path: Path = DEFAULT_VALIDATION_REPORT_PATH,
) -> Path:
    """検証レポートをJSONとして保存する."""
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    df_loaded = load_from_sqlite(DEFAULT_DB_PATH)
    report = validate_race_dataframe(df_loaded)
    filtered_df, filter_stats = clean_and_filter_races(df_loaded)
    report["flat_training_filter_stats"] = filter_stats
    save_validation_report(report)

    print("=== VALIDATION SUMMARY ===")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("=== DUPLICATES ===")
    print(json.dumps(report["duplicates"], ensure_ascii=False, indent=2))
    print("=== ANOMALIES ===")
    print(json.dumps(report["anomalies"], ensure_ascii=False, indent=2))
    print("=== FILTER STATS (FLAT RACES) ===")
    print(json.dumps(filter_stats, ensure_ascii=False, indent=2))
    print("=== FINDINGS ===")
    for f in report["findings"]:
        print("-", f)
