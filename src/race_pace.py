"""STEP 4 (一部): 脚質推定・レース想定ペース・脚質相性スコア算出モジュール.

【脚質判定方法】
- 過去走のコーナー通過順位（例: '7-3-1'）から最初の通過順位を抽出し、
  出走頭数で正規化した通過位置比率 pos_ratio = (first_corner - 1) / max(num_runners - 1, 1)
  を算出する（0.0 = 先頭、1.0 = 最後方）。
- 各馬について、予測対象レースより前の直近5走の pos_ratio 平均（および1〜2番手通過率）から
  以下の4区分に分類する（過去データがない場合は '不明'）：
    - 逃げ: 平均 pos_ratio <= 0.15 または 過去直近5走の2番手以内通過率 >= 0.50
    - 先行: 0.15 < 平均 pos_ratio <= 0.40
    - 差し: 0.40 < 平均 pos_ratio <= 0.72
    - 追込: 平均 pos_ratio > 0.72

【想定ペースの計算方法】
- 同一レース内の全出走馬の事前推定脚質を集計し、逃げ馬頭数・先行馬頭数・先行勢比率から決定：
    - ハイ: 逃げ馬 >= 3頭、または (逃げ馬 >= 2頭 かつ (逃げ+先行)/頭数 >= 0.45)
    - スロー: 逃げ馬 == 0頭 かつ (逃げ+先行)/頭数 <= 0.25
    - ミドル: 上記以外
- 連続値スコア expected_pace_score = (2 * 逃げ馬頭数 + 1 * 先行馬頭数) / max(頭数, 1)

【リーク防止】
- 当該レース自身の corner_positions は一切使用せず、必ず shift(1) 以降の過去走のみを使用する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 脚質 × 想定ペースの相性スコア表（正: 有利、負: 不利）
PACE_STYLE_COMPATIBILITY_MAP: dict[tuple[str, str], float] = {
    ("ハイ", "逃げ"): -1.0,
    ("ハイ", "先行"): -0.3,
    ("ハイ", "差し"): 1.0,
    ("ハイ", "追込"): 0.8,
    ("ミドル", "逃げ"): 0.1,
    ("ミドル", "先行"): 0.4,
    ("ミドル", "差し"): 0.3,
    ("ミドル", "追込"): -0.2,
    ("スロー", "逃げ"): 1.0,
    ("スロー", "先行"): 0.7,
    ("スロー", "差し"): -0.4,
    ("スロー", "追込"): -1.0,
}


def extract_corner_metrics(
    corner_positions: pd.Series,
    num_runners: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """コーナー通過順位文字列から最初の通過位置比率・最終コーナー位置比率・2番手以内フラグを返す."""
    s = corner_positions.astype("object")
    mask = s.notna()
    first_pos = pd.Series(np.nan, index=corner_positions.index, dtype="float64")
    last_pos = pd.Series(np.nan, index=corner_positions.index, dtype="float64")

    if mask.any():
        str_vals = s[mask].astype(str).str.strip()
        first_str = str_vals.str.split("-").str[0]
        last_str = str_vals.str.split("-").str[-1]
        first_pos.loc[mask] = pd.to_numeric(first_str, errors="coerce")
        last_pos.loc[mask] = pd.to_numeric(last_str, errors="coerce")

    denom = (pd.to_numeric(num_runners, errors="coerce") - 1.0).clip(lower=1.0)
    early_ratio = ((first_pos - 1.0) / denom).clip(lower=0.0, upper=1.0)
    late_ratio = ((last_pos - 1.0) / denom).clip(lower=0.0, upper=1.0)
    is_front2 = (first_pos <= 2.0).where(first_pos.notna(), np.nan)
    return early_ratio, late_ratio, is_front2


def classify_running_style(
    past_early_ratio: pd.Series,
    past_front2_rate: pd.Series,
) -> pd.Series:
    """過去の通過位置比率・2番手以内通過率から脚質（逃げ/先行/差し/追込/不明）を判定する."""
    style = pd.Series("不明", index=past_early_ratio.index, dtype="object")
    valid = past_early_ratio.notna()
    if not valid.any():
        return style

    is_nige = valid & (
        (past_early_ratio <= 0.15)
        | (past_front2_rate.fillna(0.0) >= 0.50)
    )
    is_senko = valid & (~is_nige) & (past_early_ratio <= 0.40)
    is_sashi = valid & (~is_nige) & (~is_senko) & (past_early_ratio <= 0.72)
    is_oikomi = valid & (~is_nige) & (~is_senko) & (~is_sashi)

    style = style.mask(is_nige, "逃げ")
    style = style.mask(is_senko, "先行")
    style = style.mask(is_sashi, "差し")
    style = style.mask(is_oikomi, "追込")
    return style


def _fast_shifted_rolling_mean(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    window: int,
) -> pd.Series:
    """shift(1) 以降の直近 window 走の平均を Python lambda なしで完全ベクトル化計算する."""
    g = df.groupby(group_col, sort=False)[value_col]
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


def add_running_style_and_pace_features(
    df: pd.DataFrame,
    horse_key_col: str = "_horse_key",
) -> pd.DataFrame:
    """時系列ソート済みDataFrameに、過去走ベースの脚質・想定ペース・相性特徴量を付与する.

    Args:
        df: (race_date, race_id, horse_number) 昇順でソート済みのDataFrame。
        horse_key_col: 馬を一意に識別する列名。

    Returns:
        脚質・展開特徴量を追加したDataFrame（元dfのコピーに列追加）。
    """
    out = df.copy()

    # 1. 各過去走のコーナー通過位置比率を算出（※当該行の値はそのまま特徴量にせず shift(1) 経由のみ使用）
    early_ratio, late_ratio, is_front2 = extract_corner_metrics(
        out["corner_positions"],
        out["num_runners"],
    )
    out["_tmp_early_ratio"] = early_ratio
    out["_tmp_late_ratio"] = late_ratio
    out["_tmp_is_front2"] = is_front2

    past_early_5 = _fast_shifted_rolling_mean(out, horse_key_col, "_tmp_early_ratio", 5)
    past_late_5 = _fast_shifted_rolling_mean(out, horse_key_col, "_tmp_late_ratio", 5)
    past_front2_5 = _fast_shifted_rolling_mean(out, horse_key_col, "_tmp_is_front2", 5)

    out["horse_past_early_pos_ratio"] = past_early_5
    out["horse_past_late_pos_ratio"] = past_late_5
    out["horse_past_front2_rate"] = past_front2_5
    out["running_style"] = classify_running_style(past_early_5, past_front2_5)

    # 2. レース単位の逃げ馬・先行馬頭数および想定ペースを算出
    is_nige_flag = (out["running_style"] == "逃げ").astype("int64")
    is_senko_flag = (out["running_style"] == "先行").astype("int64")

    out["race_nige_count"] = is_nige_flag.groupby(out["race_id"], sort=False).transform("sum")
    out["race_senko_count"] = is_senko_flag.groupby(out["race_id"], sort=False).transform("sum")

    runners = pd.to_numeric(out["num_runners"], errors="coerce").clip(lower=1.0)
    out["race_front_runner_ratio"] = (
        (out["race_nige_count"] + out["race_senko_count"]) / runners
    )
    out["expected_pace_score"] = (
        (2.0 * out["race_nige_count"] + 1.0 * out["race_senko_count"]) / runners
    )

    is_high = (out["race_nige_count"] >= 3) | (
        (out["race_nige_count"] >= 2) & (out["race_front_runner_ratio"] >= 0.45)
    )
    is_slow = (out["race_nige_count"] == 0) & (out["race_front_runner_ratio"] <= 0.25)
    out["expected_pace"] = np.where(is_high, "ハイ", np.where(is_slow, "スロー", "ミドル"))

    # 3. 各馬の脚質 × 想定ペースの相性スコア（脚質不明は欠損 NaN のまま保持）
    pace_style_pairs = list(zip(out["expected_pace"], out["running_style"]))
    out["pace_style_compatibility"] = [
        PACE_STYLE_COMPATIBILITY_MAP.get(pair, np.nan) for pair in pace_style_pairs
    ]

    # 一時列を削除（当該レースの通過順位リーク源を完全に破棄）
    out = out.drop(columns=["_tmp_early_ratio", "_tmp_late_ratio", "_tmp_is_front2"])
    return out
