"""オッズ・市場統合確率・期待値・Harvilleモデルに基づく買い目提案モジュール（画面5用）.

設計方針（2023–2024年 南関6,313レースの実証検証に基づく改善版）:
- 単勝・複勝・馬連・ワイド・馬単・3連複オッズはモデルの勝率予測（特徴量）には一切使用せず、
  予測済み勝率と市場オッズの統合評価（市場乖離ガード・期待値評価）および資金配分専用に用いる。
- モデル予測勝率と市場暗示勝率をベイズ縮小的に統合した `blended_win_prob`
  （0.35 * モデル勝率 + 0.65 * 市場勝率）を買い目軸・組合せ確率に用いることで、
  大穴の過大評価（Winner's Curse）を抑止しつつモデル独自の優位性を活かす。
- 複勝・ワイドの3着内確率は、直接3着内予測モデル（`predicted_top3_prob`）と
  Harville確率モデルを組み合わせて高精度に推定する。
- レースの確信度とモデル×市場の整合性から「勝負レース / 狙い目レース / 標準推奨 / 見送り推奨」
  の4段階グレードを自動判定し、トリガミを抑えた少数点集中配分を提案する。
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

# モデル予測と市場暗示確率の統合ウェイト（2023–2024検証に基づく設定）
MODEL_BLEND_WEIGHT = 0.35
MARKET_BLEND_WEIGHT = 0.65

# 当日パドック気配・状態の評価オプションと勝率補正係数
PADDOCK_STATUS_DEFAULT = "ー 普通"
PADDOCK_MULTIPLIERS: dict[str, float] = {
    "◎ 絶好調（好気配・歩様抜群）": 1.25,
    "○ 良好（落ち着き・張り良好）": 1.10,
    "ー 普通": 1.00,
    "△ やや不安（発汗・チャカつき）": 0.72,
    "× 明確なマイナス（元気なし・暴れ）": 0.35,
    "🚫 消し（買い目から完全除外）": 0.00,
}
PADDOCK_STATUS_OPTIONS: list[str] = list(PADDOCK_MULTIPLIERS.keys())

BUDGET_MODE_OPTIONS: list[str] = [
    "勝負レースのみ厚め（標準・見送りは¥0）",
    "強弱メリハリ配分（勝負3倍・狙い目1.5倍・標準1倍・見送り¥0）",
    "全レース定額（入力予算そのまま）",
]


def compute_grade_adjusted_budget(
    base_budget_yen: int,
    race_grade: str,
    budget_mode: str = "勝負レースのみ厚め（標準・見送りは¥0）",
    hot_multiplier: float = 3.0,
) -> tuple[int, float, str]:
    """レース判定グレードと資金管理モードに応じた推奨投資額（100円単位）を算出する."""
    base = max(int(base_budget_yen), 0)
    mult_hot = max(float(hot_multiplier), 1.0)

    def _round100(val: float) -> int:
        if val < 100.0:
            return 0
        return int(round(val / 100.0)) * 100

    if budget_mode.startswith("全レース定額"):
        return _round100(base), 1.0, "全レース定額モードのため入力予算をそのまま配分します。"

    if race_grade.startswith("🔥"):
        eff = _round100(base * mult_hot)
        return eff, mult_hot, f"🔥 勝負レース判定のため、基本予算 ¥{base:,} の **{mult_hot:.1f}倍（¥{eff:,}）** を厚めに配分します。"

    if race_grade.startswith("⭐"):
        if budget_mode.startswith("勝負レースのみ厚め"):
            eff = _round100(base * 1.0)
            return eff, 1.0, f"⭐ 狙い目レース判定のため、基本予算通り **¥{eff:,}**（1.0倍）で勝負します（強軸のみ厚め）。"
        eff = _round100(base * 1.5)
        return eff, 1.5, f"⭐ 狙い目レース判定のため、基本予算の **1.5倍（¥{eff:,}）** を配分します。"

    if race_grade.startswith("⚠️"):
        return 0, 0.0, "⚠️ 見送り推奨レースのため、資金保護を優先して **投資 ¥0（ケン）** を推奨します。"

    # ✅ 標準推奨レース
    if budget_mode.startswith("勝負レースのみ厚め"):
        return 0, 0.0, "「勝負レースのみ厚め」モードのため、標準レースは **投資 ¥0（見送り）** として資金を温存します。"
    eff = _round100(base)
    return eff, 1.0, f"✅ 標準推奨レースのため、基本予算 **¥{eff:,}**（1.0倍）で手堅く配分します。"


def compute_harville_place_probs(win_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Harville モデルにより各馬の推定連対率（2着以内）と推定複勝率（3着以内）を算出する."""
    p = np.asarray(win_probs, dtype=np.float64)
    total = float(p.sum())
    if total <= 0:
        n = len(p)
        p = np.full(n, 1.0 / max(n, 1))
    else:
        p = p / total

    n = len(p)
    if n <= 1:
        return np.ones(n), np.ones(n)

    prob_2nd = np.zeros(n, dtype=np.float64)
    for a in range(n):
        denom1 = max(1.0 - p[a], 1e-9)
        for i in range(n):
            if i == a:
                continue
            prob_2nd[i] += p[a] * (p[i] / denom1)

    top2 = np.clip(p + prob_2nd, 0.0, 1.0)
    if n <= 2:
        return top2, np.ones(n)

    prob_3rd = np.zeros(n, dtype=np.float64)
    for a in range(n):
        denom1 = max(1.0 - p[a], 1e-9)
        for b in range(n):
            if b == a:
                continue
            p_ab = p[a] * (p[b] / denom1)
            denom2 = max(1.0 - p[a] - p[b], 1e-9)
            for i in range(n):
                if i == a or i == b:
                    continue
                prob_3rd[i] += p_ab * (p[i] / denom2)

    top3 = np.clip(top2 + prob_3rd, 0.0, 1.0)
    return top2, top3


def harville_exacta_prob(p: np.ndarray, i: int, j: int) -> float:
    """馬単 (i -> j) の推定的中確率."""
    return float(p[i] * p[j] / max(1.0 - p[i], 1e-9))


def harville_quinella_prob(p: np.ndarray, i: int, j: int) -> float:
    """馬連 (i - j) の推定的中確率."""
    return harville_exacta_prob(p, i, j) + harville_exacta_prob(p, j, i)


def harville_trio_prob(p: np.ndarray, i: int, j: int, k: int) -> float:
    """3連複 (i - j - k) の推定的中確率（6順列の和）."""
    total = 0.0
    for a, b, c in permutations((i, j, k)):
        d1 = max(1.0 - p[a], 1e-9)
        d2 = max(1.0 - p[a] - p[b], 1e-9)
        total += p[a] * (p[b] / d1) * (p[c] / d2)
    return float(total)


def harville_wide_prob(p: np.ndarray, i: int, j: int) -> float:
    """ワイド (i - j が共に3着以内) の推定的中確率."""
    n = len(p)
    if n <= 2:
        return 1.0
    total = 0.0
    for k in range(n):
        if k == i or k == j:
            continue
        total += harville_trio_prob(p, i, j, k)
    return float(np.clip(total, 0.0, 1.0))


def _grade_ev(ev: float) -> str:
    if pd.isna(ev):
        return "オッズ未取得"
    if ev >= 1.15:
        return "◎ 妙味大"
    if ev >= 1.00:
        return "○ 妙味あり"
    if ev >= 0.85:
        return "▲ 適正圏"
    if ev >= 0.70:
        return "△ やや割高"
    return "× 割高"


def analyze_odds_and_value(pred_df: pd.DataFrame) -> pd.DataFrame:
    """予測結果と単勝/複勝オッズから、市場統合勝率・期待値(EV)・3着内確率を算出する."""
    df = pred_df.sort_values(["predicted_rank", "horse_number"]).reset_index(drop=True).copy()
    probs = pd.to_numeric(df["predicted_win_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if probs.sum() > 0:
        probs = probs / probs.sum()
    else:
        probs = np.full(len(df), 1.0 / max(len(df), 1))

    df["predicted_win_prob"] = probs

    odds = pd.to_numeric(df.get("win_odds", pd.Series(np.nan, index=df.index)), errors="coerce")
    odds = odds.where(odds >= 1.0, np.nan)
    df["win_odds"] = odds

    inv_odds = np.where(odds.notna() & (odds > 0), 1.0 / odds, np.nan)
    inv_sum = float(np.nansum(inv_odds))
    has_full_market = bool(inv_sum > 0 and odds.notna().sum() >= max(2, int(len(df) * 0.5)))

    if inv_sum > 0:
        mkt_prob = inv_odds / inv_sum
        df["market_win_prob"] = mkt_prob
        df["market_rank"] = odds.rank(method="min", ascending=True)
    else:
        df["market_win_prob"] = np.nan
        df["market_rank"] = np.nan

    # モデル×市場の統合勝率（オッズ欠損馬はモデル勝率を保持して正規化）
    if has_full_market:
        raw_blend = np.where(
            np.isfinite(df["market_win_prob"].to_numpy(dtype=np.float64)),
            MODEL_BLEND_WEIGHT * probs + MARKET_BLEND_WEIGHT * df["market_win_prob"].to_numpy(dtype=np.float64),
            probs,
        )
        b_sum = float(np.nansum(raw_blend))
        blended = raw_blend / b_sum if b_sum > 0 else probs
    else:
        blended = probs.copy()

    df["base_blended_win_prob"] = blended

    # パドック評価（当日気配・発汗・元気なし・暴れ・完全除外）の反映
    if "paddock_status" in df.columns:
        paddock_labels = (
            df["paddock_status"]
            .fillna(PADDOCK_STATUS_DEFAULT)
            .astype(str)
            .map(lambda s: s if s in PADDOCK_MULTIPLIERS else PADDOCK_STATUS_DEFAULT)
        )
    else:
        paddock_labels = pd.Series(PADDOCK_STATUS_DEFAULT, index=df.index, dtype="object")
    df["paddock_status"] = paddock_labels
    p_factors = paddock_labels.map(PADDOCK_MULTIPLIERS).astype(float).to_numpy(dtype=np.float64)
    df["paddock_factor"] = p_factors

    if "paddock_note" not in df.columns:
        df["paddock_note"] = ""
    else:
        df["paddock_note"] = df["paddock_note"].fillna("").astype(str)

    adj_raw = blended * p_factors
    adj_sum = float(np.nansum(adj_raw))
    if adj_sum > 0:
        blended_adj = adj_raw / adj_sum
    else:
        blended_adj = np.zeros_like(blended)

    df["blended_win_prob"] = blended_adj
    df["blended_rank"] = (
        pd.Series(blended_adj, index=df.index).rank(method="first", ascending=False).astype(int)
    )

    # 連対率・3着内率（パドック補正後の統合確率ベースの Harville ＋ 直接3着内モデルがあれば合成）
    if adj_sum > 0:
        top2_h, top3_h = compute_harville_place_probs(blended_adj)
        # 除外馬（factor == 0）は確実に 0.0 とする
        top2_h = np.where(p_factors <= 0.0, 0.0, top2_h)
        top3_h = np.where(p_factors <= 0.0, 0.0, top3_h)
    else:
        top2_h = np.zeros(len(df), dtype=np.float64)
        top3_h = np.zeros(len(df), dtype=np.float64)

    df["est_top2_prob"] = top2_h
    if "predicted_top3_prob" in df.columns and pd.to_numeric(df["predicted_top3_prob"], errors="coerce").notna().any():
        direct_t3 = np.clip(
            pd.to_numeric(df["predicted_top3_prob"], errors="coerce").to_numpy(dtype=np.float64),
            1e-6,
            1.0 - 1e-6,
        )
        # パドック係数をオッズ比スケーリングで滑らかに反映（除外馬は0）
        direct_t3_adj = np.where(
            p_factors <= 0.0,
            0.0,
            (direct_t3 * p_factors) / np.maximum(direct_t3 * p_factors + (1.0 - direct_t3), 1e-9),
        )
        if has_full_market:
            est_t3 = np.where(
                np.isfinite(direct_t3_adj),
                MODEL_BLEND_WEIGHT * direct_t3_adj + MARKET_BLEND_WEIGHT * top3_h,
                top3_h,
            )
        else:
            est_t3 = np.where(np.isfinite(direct_t3_adj), direct_t3_adj, top3_h)
        est_t3 = np.where(p_factors <= 0.0, 0.0, est_t3)
        df["est_place_prob"] = np.clip(est_t3, 0.0, 1.0)
    else:
        df["est_place_prob"] = top3_h

    # 純モデル期待値（後方互換・分析表示用）と市場統合期待値（買い目判断用）
    df["win_ev"] = df["predicted_win_prob"] * df["win_odds"]
    df["blended_ev"] = df["blended_win_prob"] * df["win_odds"]
    df["value_ratio"] = np.where(
        df["market_win_prob"].notna() & (df["market_win_prob"] > 0),
        df["predicted_win_prob"] / df["market_win_prob"],
        np.nan,
    )
    df["kelly_fraction"] = np.where(
        df["blended_ev"].notna() & (df["win_odds"] > 1.0) & (df["blended_ev"] > 1.0),
        (df["blended_ev"] - 1.0) / (df["win_odds"] - 1.0),
        0.0,
    )
    df["value_grade"] = [_grade_ev(v) for v in df["blended_ev"]]

    if "place_odds_low" in df.columns:
        p_low = pd.to_numeric(df["place_odds_low"], errors="coerce").where(lambda s: s >= 1.0, np.nan)
        df["place_odds_low"] = p_low
        df["place_ev_low"] = df["est_place_prob"] * p_low
    else:
        df["place_odds_low"] = np.nan
        df["place_ev_low"] = np.nan

    return df


def assess_race_betting_quality(value_df: pd.DataFrame) -> dict[str, Any]:
    """モデル確信度・市場整合性・当日パドック評価からレースの購入推奨度を判定する."""
    df = value_df.sort_values(["predicted_rank", "horse_number"]).reset_index(drop=True)
    top1 = df.iloc[0]
    p1 = float(top1["predicted_win_prob"])
    p2 = float(df.iloc[1]["predicted_win_prob"]) if len(df) >= 2 else 0.0
    p_gap = p1 - p2

    has_odds = bool(df["win_odds"].notna().any())
    top1_od = float(top1["win_odds"]) if pd.notna(top1.get("win_odds")) else float("nan")
    top1_mrk = float(top1["market_rank"]) if pd.notna(top1.get("market_rank")) else float("nan")
    blend_probs = df["blended_win_prob"].to_numpy(dtype=np.float64)
    p_factors = (
        df["paddock_factor"].to_numpy(dtype=np.float64)
        if "paddock_factor" in df.columns
        else np.ones(len(df), dtype=np.float64)
    )
    active_count = int((p_factors > 0.0).sum())
    if active_count < 2 or float(blend_probs.sum()) <= 0.0:
        return {
            "race_grade": "⚠️ 見送り推奨（パドック除外多数）",
            "should_skip": True,
            "confidence_level": "低（注意）",
            "grade_reason": "パドック評価で購入対象馬が2頭未満になったため、このレースは見送り（ケン）を推奨します。",
        }

    b_top_idx = int(np.argmax(blend_probs))
    b_top_prob = float(blend_probs[b_top_idx])
    b_top_row = df.iloc[b_top_idx]
    b_top_pf = float(p_factors[b_top_idx])
    top1_pf = float(p_factors[0])

    # 0. パドック由来の軸馬不安チェック
    if b_top_pf < 1.0:
        return {
            "race_grade": "⚠️ 見送り推奨（軸馬パドック不安）",
            "should_skip": True,
            "confidence_level": "低（パドック減点）",
            "grade_reason": (
                f"最有力軸の {int(b_top_row['horse_number'])}番 {b_top_row['horse_name']} にパドック減点"
                f"（{b_top_row.get('paddock_status', '')}）が入っています。"
                "軸馬の状態に不安があるレースは無理に買わず見送り推奨です。"
            ),
        }

    paddock_downgrade_note = ""
    if top1_pf <= 0.40:
        paddock_downgrade_note = (
            f"（※元のモデル1位 {int(top1['horse_number'])}番 {top1['horse_name']} はパドック評価「{top1.get('paddock_status', '')}」により"
            f"大幅減点・除外し、状態の良い {int(b_top_row['horse_number'])}番 {b_top_row['horse_name']} へ軸を切り替えています）"
        )

    # 1. 市場乖離・混戦の危険レース（歴史的に回収率が急落するゾーン）
    if top1_pf > 0.40 and has_odds and pd.notna(top1_mrk) and (top1_mrk >= 4.0 or (pd.notna(top1_od) and top1_od >= 10.0)):
        return {
            "race_grade": "⚠️ 見送り推奨（市場乖離）",
            "should_skip": True,
            "confidence_level": "低（注意）",
            "grade_reason": (
                f"モデル1位の {int(top1['horse_number'])}番 {top1['horse_name']} が市場では"
                f"{int(top1_mrk)}番人気（単勝 {top1_od:.1f}倍）と評価が大きく割れています。"
                "過去データではこのような乖離レースの回収率が大きく落ち込むため、"
                "見送り（ケン）か、市場統合軸への控えめな投資を推奨します。"
            ),
        }

    # 2. 強軸・勝負レース（モデル1位＝市場統合1位 かつ 統合勝率 >= 42%、またはパドック加点後の強軸）
    if (b_top_idx == 0 or top1_pf <= 0.40) and b_top_prob >= 0.42 and b_top_pf >= 1.0:
        return {
            "race_grade": "🔥 勝負レース（強軸）",
            "should_skip": False,
            "confidence_level": "最高",
            "grade_reason": (
                f"統合軸の {int(b_top_row['horse_number'])}番 {b_top_row['horse_name']} は統合勝率 {b_top_prob*100:.1f}%"
                f"（2位差 {p_gap*100:+.1f}pt）と抜けた存在でパドック不安もありません。"
                f"過去検証で複勝・本命堅実型の回収率が最も高い勝負ゾーンです。{paddock_downgrade_note}"
            ),
        }

    # 3. 妙味2番人気レース（モデル1位＝市場2番人気 かつ 単勝2.0〜5.0倍 かつ パドック良好以上）
    if top1_pf >= 1.0 and has_odds and pd.notna(top1_mrk) and top1_mrk == 2.0 and pd.notna(top1_od) and 2.0 <= top1_od <= 5.0:
        return {
            "race_grade": "⭐ 狙い目レース（妙味2番人気）",
            "should_skip": False,
            "confidence_level": "高（妙味）",
            "grade_reason": (
                f"モデル本命の {int(top1['horse_number'])}番 {top1['horse_name']} が市場2番人気（単勝 {top1_od:.1f}倍）の好オッズ帯です。"
                "過去検証で単勝・馬連の回収率が大きく伸びやすい狙い目パターンです。"
            ),
        }

    # 4. 接戦・混戦レース（本命勝率が低い）
    if (p1 < 0.22 and b_top_prob < 0.26) or (top1_pf <= 0.40 and b_top_prob < 0.30):
        return {
            "race_grade": "⚠️ 見送り推奨（大混戦）",
            "should_skip": True,
            "confidence_level": "低（混戦）",
            "grade_reason": (
                f"抜けた軸馬がおらず（統合最上位 {b_top_prob*100:.1f}%）、紛れが大きい混戦模様です。"
                f"回収率重視なら見送り推奨です。{paddock_downgrade_note}"
            ),
        }

    # 5. 標準推奨レース
    return {
        "race_grade": "✅ 標準推奨レース",
        "should_skip": False,
        "confidence_level": "中〜高",
        "grade_reason": (
            f"モデル評価と市場オッズの整合性が取れています（統合軸勝率 {b_top_prob*100:.1f}%）。"
            f"トリガミを避けるため少数点に絞った配分が有効です。{paddock_downgrade_note}"
        ),
    }


def build_multi_bet_ev_tables(
    value_df: pd.DataFrame,
    multi_odds: dict[str, Any] | None,
    top_n: int = 20,
) -> dict[str, pd.DataFrame]:
    """馬連・ワイド・馬単・3連複の実オッズと市場統合Harville確率から期待値ランキング表を生成する."""
    empty_result = {
        "馬連": pd.DataFrame(),
        "ワイド": pd.DataFrame(),
        "馬単": pd.DataFrame(),
        "3連複": pd.DataFrame(),
    }
    if not multi_odds:
        return empty_result

    df = value_df.sort_values(["predicted_rank", "horse_number"]).reset_index(drop=True)
    prob_col = "blended_win_prob" if "blended_win_prob" in df.columns else "predicted_win_prob"
    probs = df[prob_col].to_numpy(dtype=np.float64)
    hnums = [int(x) for x in df["horse_number"].tolist()]
    names = df["horse_name"].astype(str).tolist()
    n = len(df)

    q_map: dict[tuple[int, int], float] = multi_odds.get("quinella") or {}
    q_rows = []
    for i, j in combinations(range(n), 2):
        key = (min(hnums[i], hnums[j]), max(hnums[i], hnums[j]))
        od = q_map.get(key)
        if od is None:
            continue
        pr = harville_quinella_prob(probs, i, j)
        ev = pr * od
        q_rows.append(
            {
                "買い目": f"{key[0]} - {key[1]}",
                "馬名組合せ": f"{names[i]} - {names[j]}",
                "推定的中率": pr,
                "実オッズ": od,
                "期待値(EV)": ev,
                "妙味判定": _grade_ev(ev),
            }
        )

    w_map: dict[tuple[int, int], tuple[float, float]] = multi_odds.get("wide") or {}
    w_rows = []
    for i, j in combinations(range(n), 2):
        key = (min(hnums[i], hnums[j]), max(hnums[i], hnums[j]))
        rng = w_map.get(key)
        if rng is None:
            continue
        low, high = rng
        pr = harville_wide_prob(probs, i, j)
        ev_low = pr * low
        w_rows.append(
            {
                "買い目": f"{key[0]} - {key[1]}",
                "馬名組合せ": f"{names[i]} - {names[j]}",
                "推定的中率": pr,
                "実オッズ": f"{low:.1f}〜{high:.1f}倍",
                "下限オッズ": low,
                "期待値(EV・下限)": ev_low,
                "妙味判定": _grade_ev(ev_low),
            }
        )

    e_map: dict[tuple[int, int], float] = multi_odds.get("exacta") or {}
    e_rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            key = (hnums[i], hnums[j])
            od = e_map.get(key)
            if od is None:
                continue
            pr = harville_exacta_prob(probs, i, j)
            ev = pr * od
            e_rows.append(
                {
                    "買い目": f"{key[0]} → {key[1]}",
                    "馬名組合せ": f"{names[i]} → {names[j]}",
                    "推定的中率": pr,
                    "実オッズ": od,
                    "期待値(EV)": ev,
                    "妙味判定": _grade_ev(ev),
                }
            )

    t_map: dict[tuple[int, int, int], float] = multi_odds.get("trio") or {}
    t_rows = []
    for i, j, k in combinations(range(n), 3):
        key = tuple(sorted((hnums[i], hnums[j], hnums[k])))
        od = t_map.get(key)  # type: ignore[arg-type]
        if od is None:
            continue
        pr = harville_trio_prob(probs, i, j, k)
        ev = pr * od
        t_rows.append(
            {
                "買い目": f"{key[0]} - {key[1]} - {key[2]}",
                "馬名組合せ": f"{names[i]} / {names[j]} / {names[k]}",
                "推定的中率": pr,
                "実オッズ": od,
                "期待値(EV)": ev,
                "妙味判定": _grade_ev(ev),
            }
        )

    def _finalize(rows: list[dict[str, Any]], ev_col: str, min_prob: float) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame()
        tdf = pd.DataFrame(rows)
        practical = tdf[tdf["推定的中率"] >= min_prob]
        target = practical if len(practical) >= 5 else tdf
        return target.sort_values([ev_col, "推定的中率"], ascending=[False, False]).head(top_n).reset_index(drop=True)

    return {
        "馬連": _finalize(q_rows, "期待値(EV)", min_prob=0.025),
        "ワイド": _finalize(w_rows, "期待値(EV・下限)", min_prob=0.06),
        "馬単": _finalize(e_rows, "期待値(EV)", min_prob=0.02),
        "3連複": _finalize(t_rows, "期待値(EV)", min_prob=0.015),
    }


def _allocate_budget_100(weights: list[float], budget_yen: int, min_unit: int = 100) -> list[int]:
    """重みに応じて 100円単位で予算を配分する（合計 <= budget_yen）."""
    n = len(weights)
    if n == 0 or budget_yen < min_unit:
        return [0] * n
    total_units = budget_yen // min_unit
    if total_units < n:
        order = np.argsort(-np.asarray(weights))
        out = [0] * n
        for idx in order[:total_units]:
            out[int(idx)] = min_unit
        return out

    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    w = w / w.sum()
    rem_units = total_units - n
    extra = np.floor(w * rem_units).astype(int)
    units = np.ones(n, dtype=int) + extra
    leftover = total_units - int(units.sum())
    if leftover > 0:
        frac = (w * rem_units) - extra
        for idx in np.argsort(-frac)[:leftover]:
            units[int(idx)] += 1
    return [int(u * min_unit) for u in units]


def generate_betting_recommendations(
    value_df: pd.DataFrame,
    budget_yen: int = 3000,
    style: str = "バランス型",
    multi_odds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """市場統合勝率・直接3着内確率・実オッズから回収率最適化された少数点買い目を提案する."""
    df = value_df.sort_values(["predicted_rank", "horse_number"]).reset_index(drop=True)
    if "blended_win_prob" not in df.columns:
        df = analyze_odds_and_value(df)

    n = len(df)
    if n < 2:
        raise ValueError("買い目提案には最低2頭以上の出走馬が必要です。")

    b_probs = df["blended_win_prob"].to_numpy(dtype=np.float64)
    p_factors = (
        df["paddock_factor"].to_numpy(dtype=np.float64)
        if "paddock_factor" in df.columns
        else np.ones(len(df), dtype=np.float64)
    )
    active_idxs = [i for i in range(n) if p_factors[i] > 0.0 and b_probs[i] > 0.0]
    b_ord = sorted(active_idxs, key=lambda i: (-b_probs[i], int(df.iloc[i]["horse_number"])))
    has_odds = bool(df["win_odds"].notna().any())

    race_quality = assess_race_betting_quality(df)

    # 予算0円（見送りモード）またはパドック除外で有効馬不足時は安全に見送り結果を返す
    if budget_yen < 100 or len(b_ord) < 2:
        multi_ev_tables = build_multi_bet_ev_tables(df, multi_odds)
        skip_msg = (
            f"レース判定は **{race_quality['race_grade']}** です。{race_quality['grade_reason']}"
            " 今回は資金保護のため **見送り（投資 ¥0）** とします。"
        )
        return {
            "style": style,
            "budget_yen": int(budget_yen),
            "total_stake_yen": 0,
            "tickets_df": pd.DataFrame(
                columns=["券種", "買い目", "推定的中率", "実オッズ", "期待値(EV)", "推奨金額(円)", "選定理由"]
            ),
            "advice_text": skip_msg,
            "pass_warning": race_quality["grade_reason"],
            "ev_positive_count": 0,
            "multi_ev_tables": multi_ev_tables,
            "race_grade": race_quality["race_grade"],
            "should_skip": True,
            "confidence_level": race_quality["confidence_level"],
            "grade_reason": race_quality["grade_reason"],
        }

    q_map: dict[tuple[int, int], float] = (multi_odds or {}).get("quinella") or {}
    w_map: dict[tuple[int, int], tuple[float, float]] = (multi_odds or {}).get("wide") or {}
    t_map: dict[tuple[int, int, int], float] = (multi_odds or {}).get("trio") or {}

    def _label(idx: int) -> str:
        r = df.iloc[idx]
        return f"{int(r['horse_number'])}番 {r['horse_name']}"

    def _hnum(idx: int) -> int:
        return int(df.iloc[idx]["horse_number"])

    def _q_info(i: int, j: int, prob: float) -> tuple[str, float | None]:
        key = (min(_hnum(i), _hnum(j)), max(_hnum(i), _hnum(j)))
        od = q_map.get(key)
        if od is None:
            return "-", None
        return f"{od:.1f}倍", round(prob * od, 2)

    def _w_info(i: int, j: int, prob: float) -> tuple[str, float | None]:
        key = (min(_hnum(i), _hnum(j)), max(_hnum(i), _hnum(j)))
        rng = w_map.get(key)
        if rng is None:
            return "-", None
        return f"{rng[0]:.1f}〜{rng[1]:.1f}倍", round(prob * rng[0], 2)

    def _t_info(a: int, b: int, c: int, prob: float) -> tuple[str, float | None]:
        key = tuple(sorted((_hnum(a), _hnum(b), _hnum(c))))
        od = t_map.get(key)  # type: ignore[arg-type]
        if od is None:
            return "-", None
        return f"{od:.1f}倍", round(prob * od, 2)

    # 市場ガード付き実用妙味候補（パドック減点なし・モデル上位4頭・単勝2.0〜12.0倍・市場5番人気以内）
    guarded_val_df = df[
        df["win_odds"].notna()
        & (df["paddock_factor"] >= 0.90)
        & (df["predicted_rank"] <= 4)
        & (df["win_odds"] >= 2.0)
        & (df["win_odds"] <= 12.0)
        & (df["market_rank"].fillna(99) <= 5)
    ].sort_values("blended_ev", ascending=False)

    ev_pos_count = int(
        (
            df["blended_ev"].notna()
            & (df["paddock_factor"] >= 0.90)
            & (df["blended_ev"] >= 0.90)
            & (df["predicted_rank"] <= 4)
            & (df["win_odds"] <= 15.0)
        ).sum()
    )

    top1 = df.iloc[0]
    anchor_idx = b_ord[0]
    partner1_idx = b_ord[1]
    partner2_idx = b_ord[2] if len(b_ord) >= 3 else b_ord[1]

    tickets: list[dict[str, Any]] = []
    pass_warning: str | None = race_quality["grade_reason"] if race_quality["should_skip"] else None

    if style == "複勝一点集中型":
        # 実証検証で最も高い回収率を示した単一戦略（全レース・勝負レースともに最高効率）
        r = df.iloc[anchor_idx]
        p_od = r["place_odds_low"]
        p_ev = r["place_ev_low"]
        amt = (budget_yen // 100) * 100
        if amt >= 100:
            tickets.append(
                {
                    "券種": "複勝",
                    "買い目": _label(anchor_idx),
                    "推定的中率": float(r["est_place_prob"]),
                    "実オッズ": f"{p_od:.1f}倍〜" if pd.notna(p_od) else "未取得",
                    "期待値(EV)": round(float(p_ev), 2) if pd.notna(p_ev) else None,
                    "推奨金額(円)": amt,
                    "選定理由": (
                        f"市場統合1位（モデル{int(r['predicted_rank'])}位 / 3着内推定 {r['est_place_prob']*100:.1f}%）"
                        "への複勝一点集中（トリガミゼロ設計）"
                    ),
                }
            )

    elif style == "本命堅実型":
        # 複勝60% + ワイド1-2 (30%) + ワイド1-3 (10%) の3点集中設計
        if len(b_ord) >= 3 and budget_yen >= 1000:
            amts = _allocate_budget_100([0.60, 0.30, 0.10], budget_yen)
        else:
            amts = _allocate_budget_100([0.65, 0.35], budget_yen)

        r0 = df.iloc[anchor_idx]
        p_od = r0["place_odds_low"]
        p_ev = r0["place_ev_low"]
        if amts[0] > 0:
            tickets.append(
                {
                    "券種": "複勝",
                    "買い目": _label(anchor_idx),
                    "推定的中率": float(r0["est_place_prob"]),
                    "実オッズ": f"{p_od:.1f}倍〜" if pd.notna(p_od) else "未取得",
                    "期待値(EV)": round(float(p_ev), 2) if pd.notna(p_ev) else None,
                    "推奨金額(円)": amts[0],
                    "選定理由": f"統合評価1位（3着内推定 {r0['est_place_prob']*100:.1f}%）を厚めの複勝軸に据えて安定回収を狙う",
                }
            )

        wp1 = harville_wide_prob(b_probs, anchor_idx, partner1_idx)
        od_txt1, ev_val1 = _w_info(anchor_idx, partner1_idx, wp1)
        if amts[1] > 0:
            tickets.append(
                {
                    "券種": "ワイド",
                    "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner1_idx)}（{df.iloc[anchor_idx]['horse_name']} - {df.iloc[partner1_idx]['horse_name']}）",
                    "推定的中率": wp1,
                    "実オッズ": od_txt1,
                    "期待値(EV)": ev_val1,
                    "推奨金額(円)": amts[1],
                    "選定理由": f"統合上位1-2位の本線ワイド（推定的中率 {wp1*100:.1f}%・点数絞り込み）",
                }
            )

        if len(amts) >= 3 and amts[2] > 0 and partner2_idx != partner1_idx:
            wp2 = harville_wide_prob(b_probs, anchor_idx, partner2_idx)
            od_txt2, ev_val2 = _w_info(anchor_idx, partner2_idx, wp2)
            tickets.append(
                {
                    "券種": "ワイド",
                    "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner2_idx)}（{df.iloc[anchor_idx]['horse_name']} - {df.iloc[partner2_idx]['horse_name']}）",
                    "推定的中率": wp2,
                    "実オッズ": od_txt2,
                    "期待値(EV)": ev_val2,
                    "推奨金額(円)": amts[2],
                    "選定理由": f"統合1位と3位の押さえワイド（推定的中率 {wp2*100:.1f}%）",
                }
            )

    elif style == "期待値・穴狙い型":
        # 市場ガード付き期待値戦略（大穴暴走を防ぎつつ中穴2〜12倍の妙味を突く）
        if not has_odds:
            pass_warning = "単勝オッズが未入力のため、市場ガード付き期待値判定ができません。オッズを取得または入力してください。"

        if not guarded_val_df.empty:
            v_idx = int(guarded_val_df.index[0])
            p1_idx = anchor_idx if anchor_idx != v_idx else partner1_idx
            p2_idx = next((idx for idx in b_ord if idx not in (v_idx, p1_idx)), partner2_idx)

            if len(b_ord) >= 4 and budget_yen >= 1000:
                amts = _allocate_budget_100([0.30, 0.30, 0.20, 0.10, 0.10], budget_yen)
            else:
                amts = _allocate_budget_100([0.35, 0.35, 0.20, 0.10], budget_yen)

            rv = df.iloc[v_idx]
            od_v = rv["win_odds"]
            ev_v = rv["blended_ev"]
            if amts[0] > 0:
                tickets.append(
                    {
                        "券種": "単勝",
                        "買い目": _label(v_idx),
                        "推定的中率": float(rv["blended_win_prob"]),
                        "実オッズ": f"{od_v:.1f}倍" if pd.notna(od_v) else "未取得",
                        "期待値(EV)": round(float(ev_v), 2) if pd.notna(ev_v) else None,
                        "推奨金額(円)": amts[0],
                        "選定理由": (
                            f"市場ガード通過の妙味軸（モデル{int(rv['predicted_rank'])}位・単勝 {od_v:.1f}倍・"
                            f"統合EV {ev_v:.2f}）"
                        ),
                    }
                )
            if amts[1] > 0:
                p_od = rv["place_odds_low"]
                p_ev = rv["place_ev_low"]
                tickets.append(
                    {
                        "券種": "複勝",
                        "買い目": _label(v_idx),
                        "推定的中率": float(rv["est_place_prob"]),
                        "実オッズ": f"{p_od:.1f}倍〜" if pd.notna(p_od) else "未取得",
                        "期待値(EV)": round(float(p_ev), 2) if pd.notna(p_ev) else None,
                        "推奨金額(円)": amts[1],
                        "選定理由": f"妙味軸の複勝押さえ（3着内推定 {rv['est_place_prob']*100:.1f}%で的中率を下支え）",
                    }
                )
            if amts[2] > 0:
                qp = harville_quinella_prob(b_probs, v_idx, p1_idx)
                od_txt, ev_q = _q_info(v_idx, p1_idx, qp)
                tickets.append(
                    {
                        "券種": "馬連",
                        "買い目": f"{_hnum(v_idx)} - {_hnum(p1_idx)}（{df.iloc[v_idx]['horse_name']} - {df.iloc[p1_idx]['horse_name']}）",
                        "推定的中率": qp,
                        "実オッズ": od_txt,
                        "期待値(EV)": ev_q,
                        "推奨金額(円)": amts[2],
                        "選定理由": f"妙味軸{_hnum(v_idx)}番から統合最有力相手{_hnum(p1_idx)}番への1点馬連",
                    }
                )
            if amts[3] > 0:
                wp = harville_wide_prob(b_probs, v_idx, p1_idx)
                od_txt, ev_w = _w_info(v_idx, p1_idx, wp)
                tickets.append(
                    {
                        "券種": "ワイド",
                        "買い目": f"{_hnum(v_idx)} - {_hnum(p1_idx)}（{df.iloc[v_idx]['horse_name']} - {df.iloc[p1_idx]['horse_name']}）",
                        "推定的中率": wp,
                        "実オッズ": od_txt,
                        "期待値(EV)": ev_w,
                        "推奨金額(円)": amts[3],
                        "選定理由": f"妙味軸{_hnum(v_idx)}番と有力相手{_hnum(p1_idx)}番のワイド押さえ",
                    }
                )
            if len(amts) >= 5 and amts[4] > 0 and len({v_idx, p1_idx, p2_idx}) == 3:
                tp = harville_trio_prob(b_probs, v_idx, p1_idx, p2_idx)
                od_txt, ev_t = _t_info(v_idx, p1_idx, p2_idx, tp)
                tickets.append(
                    {
                        "券種": "3連複",
                        "買い目": f"{_hnum(v_idx)} - {_hnum(p1_idx)} - {_hnum(p2_idx)}",
                        "推定的中率": tp,
                        "実オッズ": od_txt,
                        "期待値(EV)": ev_t,
                        "推奨金額(円)": amts[4],
                        "選定理由": "妙味軸＋統合上位2頭の少数点3連複（上振れ狙い）",
                    }
                )
        else:
            if has_odds and pass_warning is None:
                pass_warning = (
                    "単勝2.0〜12.0倍かつ市場5番人気以内の妙味軸候補が見つかりませんでした。"
                    "回収率重視なら見送りも有効です。以下は統合上位馬への少数点参考配分です。"
                )
            amts = _allocate_budget_100([0.40, 0.30, 0.30] if len(b_ord) >= 3 else [0.60, 0.40], budget_yen)
            r0 = df.iloc[anchor_idx]
            if amts[0] > 0:
                tickets.append(
                    {
                        "券種": "単勝",
                        "買い目": _label(anchor_idx),
                        "推定的中率": float(r0["blended_win_prob"]),
                        "実オッズ": f"{r0['win_odds']:.1f}倍" if pd.notna(r0["win_odds"]) else "未取得",
                        "期待値(EV)": round(float(r0["blended_ev"]), 2) if pd.notna(r0["blended_ev"]) else None,
                        "推奨金額(円)": amts[0],
                        "選定理由": "統合評価1位の単勝1点狙い",
                    }
                )
            if amts[1] > 0:
                qp = harville_quinella_prob(b_probs, anchor_idx, partner1_idx)
                od_txt, ev_q = _q_info(anchor_idx, partner1_idx, qp)
                tickets.append(
                    {
                        "券種": "馬連",
                        "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner1_idx)}（{df.iloc[anchor_idx]['horse_name']} - {df.iloc[partner1_idx]['horse_name']}）",
                        "推定的中率": qp,
                        "実オッズ": od_txt,
                        "期待値(EV)": ev_q,
                        "推奨金額(円)": amts[1],
                        "選定理由": "統合上位1-2位の馬連1点",
                    }
                )
            if len(amts) >= 3 and amts[2] > 0 and len({anchor_idx, partner1_idx, partner2_idx}) == 3:
                tp = harville_trio_prob(b_probs, anchor_idx, partner1_idx, partner2_idx)
                od_txt, ev_t = _t_info(anchor_idx, partner1_idx, partner2_idx, tp)
                tickets.append(
                    {
                        "券種": "3連複",
                        "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner1_idx)} - {_hnum(partner2_idx)}",
                        "推定的中率": tp,
                        "実オッズ": od_txt,
                        "期待値(EV)": ev_t,
                        "推奨金額(円)": amts[2],
                        "選定理由": "統合上位3頭の3連複1点",
                    }
                )

    else:  # バランス型（4点集中: 複勝40% + 単勝20% + 馬連20% + ワイド20%）
        amts = _allocate_budget_100([0.40, 0.20, 0.20, 0.20], budget_yen)

        # 妙味2番人気レースなら単勝だけモデル1位（85.7%回収帯）を狙う
        is_value_2nd = race_quality["race_grade"].startswith("⭐")
        win_idx = 0 if is_value_2nd else anchor_idx

        r_anc = df.iloc[anchor_idx]
        if amts[0] > 0:
            p_od = r_anc["place_odds_low"]
            p_ev = r_anc["place_ev_low"]
            tickets.append(
                {
                    "券種": "複勝",
                    "買い目": _label(anchor_idx),
                    "推定的中率": float(r_anc["est_place_prob"]),
                    "実オッズ": f"{p_od:.1f}倍〜" if pd.notna(p_od) else "未取得",
                    "期待値(EV)": round(float(p_ev), 2) if pd.notna(p_ev) else None,
                    "推奨金額(円)": amts[0],
                    "選定理由": f"統合1位（3着内推定 {r_anc['est_place_prob']*100:.1f}%）の複勝で回収率の土台を確保",
                }
            )

        r_win = df.iloc[win_idx]
        if amts[1] > 0:
            od_v = r_win["win_odds"]
            ev_v = r_win["blended_ev"]
            tickets.append(
                {
                    "券種": "単勝",
                    "買い目": _label(win_idx),
                    "推定的中率": float(r_win["blended_win_prob"]),
                    "実オッズ": f"{od_v:.1f}倍" if pd.notna(od_v) else "未取得",
                    "期待値(EV)": round(float(ev_v), 2) if pd.notna(ev_v) else None,
                    "推奨金額(円)": amts[1],
                    "選定理由": (
                        f"妙味2番人気狙い（モデル1位・単勝 {od_v:.1f}倍）の単勝1点"
                        if is_value_2nd and pd.notna(od_v)
                        else f"統合1位（統合勝率 {r_win['blended_win_prob']*100:.1f}%）の単勝1点"
                    ),
                }
            )

        if amts[2] > 0:
            qp = harville_quinella_prob(b_probs, anchor_idx, partner1_idx)
            od_txt, ev_q = _q_info(anchor_idx, partner1_idx, qp)
            tickets.append(
                {
                    "券種": "馬連",
                    "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner1_idx)}（{df.iloc[anchor_idx]['horse_name']} - {df.iloc[partner1_idx]['horse_name']}）",
                    "推定的中率": qp,
                    "実オッズ": od_txt,
                    "期待値(EV)": ev_q,
                    "推奨金額(円)": amts[2],
                    "選定理由": f"統合1-2位の本線1点馬連（推定的中率 {qp*100:.1f}%・トリガミ抑制）",
                }
            )

        if amts[3] > 0:
            wp = harville_wide_prob(b_probs, anchor_idx, partner1_idx)
            od_txt, ev_w = _w_info(anchor_idx, partner1_idx, wp)
            tickets.append(
                {
                    "券種": "ワイド",
                    "買い目": f"{_hnum(anchor_idx)} - {_hnum(partner1_idx)}（{df.iloc[anchor_idx]['horse_name']} - {df.iloc[partner1_idx]['horse_name']}）",
                    "推定的中率": wp,
                    "実オッズ": od_txt,
                    "期待値(EV)": ev_w,
                    "推奨金額(円)": amts[3],
                    "選定理由": f"統合1-2位の本線1点ワイド（推定的中率 {wp*100:.1f}%）",
                }
            )

    tickets_df = pd.DataFrame(tickets)
    total_stake = int(tickets_df["推奨金額(円)"].sum()) if not tickets_df.empty else 0

    advice_parts = [
        f"レース判定は **{race_quality['race_grade']}** です。{race_quality['grade_reason']}",
        f" モデル本命は **{_label(0)}**（純モデル勝率 {top1['predicted_win_prob']*100:.1f}%）",
    ]
    if anchor_idx != 0:
        advice_parts.append(
            f"ですが、市場オッズとの乖離を補正した統合軸は **{_label(anchor_idx)}**（統合勝率 {df.iloc[anchor_idx]['blended_win_prob']*100:.1f}% / 3着内推定 {df.iloc[anchor_idx]['est_place_prob']*100:.1f}%）となるため、軸のブレを抑えた配分にしています。"
        )
    else:
        advice_parts.append(
            f"で、市場統合評価でも1位（統合勝率 {top1['blended_win_prob']*100:.1f}% / 3着内推定 {top1['est_place_prob']*100:.1f}%）と一致しています。"
        )
    if not guarded_val_df.empty:
        best_v = guarded_val_df.iloc[0]
        if int(best_v["horse_number"]) != _hnum(anchor_idx):
            advice_parts.append(
                f" なお、オッズ2〜12倍の妙味ゾーンでは **{int(best_v['horse_number'])}番 {best_v['horse_name']}**（モデル{int(best_v['predicted_rank'])}位・単勝 {best_v['win_odds']:.1f}倍・統合EV {best_v['blended_ev']:.2f}）に注目です。"
            )
    elif not has_odds:
        advice_parts.append(
            " オッズを取得・入力いただくと、市場乖離ガードおよび全券種の実オッズ期待値（EV）が自動反映されます。"
        )

    # パドック変更馬がある場合はサマリーに明記
    paddock_changed = df[df["paddock_status"] != PADDOCK_STATUS_DEFAULT]
    if not paddock_changed.empty:
        p_items = [
            f"{int(r['horse_number'])}番 {r['horse_name']}（{r['paddock_status']}"
            + (f"：{r['paddock_note']}" if r.get("paddock_note") else "")
            + "）"
            for _, r in paddock_changed.iterrows()
        ]
        advice_parts.append(f" 当日パドック評価を反映済み：{', '.join(p_items)}。")

    multi_ev_tables = build_multi_bet_ev_tables(df, multi_odds)

    return {
        "style": style,
        "budget_yen": budget_yen,
        "total_stake_yen": total_stake,
        "tickets_df": tickets_df,
        "advice_text": "".join(advice_parts),
        "pass_warning": pass_warning,
        "ev_positive_count": ev_pos_count,
        "multi_ev_tables": multi_ev_tables,
        "race_grade": race_quality["race_grade"],
        "should_skip": race_quality["should_skip"],
        "confidence_level": race_quality["confidence_level"],
        "grade_reason": race_quality["grade_reason"],
    }
