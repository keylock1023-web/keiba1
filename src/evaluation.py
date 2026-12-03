"""STEP 6: 時系列テストデータに対する勝率予測モデルの評価・校正・回収率検証モジュール."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def normalize_race_probabilities(
    df: pd.DataFrame,
    raw_prob_col: str = "raw_win_prob",
    race_id_col: str = "race_id",
    method: str = "proportional",
    temperature: float = 1.0,
) -> pd.Series:
    """同一レース内の各馬の推定勝率の合計が 1.0 (100%) になるよう正規化する.

    Args:
        df: レースIDと生予測確率を含むDataFrame。
        raw_prob_col: LightGBM等が出力した生確率列。
        race_id_col: レースID列。
        method:
            - "proportional" (デフォルト): p_i / sum_j(p_j) の比例正規化。
              合計が0以下の場合は均等確率 1/N を付与。
            - "softmax_logit": logit(p_i) / T に Softmax を適用して合計1.0に正規化。
        temperature: softmax_logit 時の温度パラメータ。
    """
    p = pd.to_numeric(df[raw_prob_col], errors="coerce").clip(1e-6, 1.0 - 1e-6)
    if method == "proportional":
        race_sum = p.groupby(df[race_id_col], sort=False).transform("sum")
        race_cnt = p.groupby(df[race_id_col], sort=False).transform("count").clip(lower=1)
        return pd.Series(
            np.where(race_sum > 0, p / race_sum, 1.0 / race_cnt),
            index=df.index,
            dtype="float64",
        )
    if method == "softmax_logit":
        logits = np.log(p / (1.0 - p)) / max(float(temperature), 1e-4)
        max_logit = logits.groupby(df[race_id_col], sort=False).transform("max")
        exp_val = np.exp(logits - max_logit)
        denom = exp_val.groupby(df[race_id_col], sort=False).transform("sum")
        return (exp_val / denom).astype("float64")
    raise ValueError(f"未対応の正規化手法です: {method}")


def compute_calibration_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    """予測勝率の校正テーブル（ビン別予測平均 vs 実測勝率）と ECE を算出する."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    valid = np.isfinite(y_t) & np.isfinite(y_p)
    y_t, y_p = y_t[valid], y_p[valid]

    if len(y_t) == 0:
        return pd.DataFrame(), float("nan")

    # 分位点ビン（予測勝率が低い領域に集中しやすいため等頻度ビンで詳細確認）
    edges = np.unique(np.quantile(y_p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    edges[0] = min(edges[0], 0.0)
    edges[-1] = max(edges[-1], 1.0)

    bin_ids = np.digitize(y_p, edges[1:-1], right=True)
    rows = []
    ece = 0.0
    total = len(y_t)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_pred = float(y_p[mask].mean())
        actual_rate = float(y_t[mask].mean())
        gap = abs(mean_pred - actual_rate)
        ece += (cnt / total) * gap
        rows.append(
            {
                "bin_index": b + 1,
                "prob_low": round(float(edges[b]), 4),
                "prob_high": round(float(edges[b + 1]), 4),
                "count": cnt,
                "mean_predicted_prob": round(mean_pred, 5),
                "actual_win_rate": round(actual_rate, 5),
                "abs_gap": round(gap, 5),
            }
        )
    return pd.DataFrame(rows), float(ece)


def evaluate_predictions(
    pred_df: pd.DataFrame,
    prob_col: str = "predicted_win_prob",
    raw_prob_col: str = "raw_win_prob",
    target_col: str = "target_win",
    race_id_col: str = "race_id",
    odds_col: str = "win_odds",
) -> dict[str, Any]:
    """勝率予測の総合評価（的中率・LogLoss・Brier・ROC-AUC・校正・単勝回収率）を実行する."""
    eval_df = pred_df.dropna(subset=[target_col, prob_col]).copy()
    if eval_df.empty:
        raise ValueError("評価可能なレコード（目的変数・予測確率ともに非欠損）が0件です。")

    # レース内順位を算出（同確率時は馬番昇順で安定化）
    eval_df = eval_df.sort_values(
        by=[race_id_col, prob_col, "horse_number"]
        if "horse_number" in eval_df.columns
        else [race_id_col, prob_col],
        ascending=[True, False, True] if "horse_number" in eval_df.columns else [True, False],
    )
    eval_df["_pred_rank"] = eval_df.groupby(race_id_col, sort=False).cumcount() + 1

    # ソート後の同一順序で y_true / y_prob / y_raw を一貫取得する
    y_true = eval_df[target_col].astype(int).to_numpy()
    y_prob = np.clip(eval_df[prob_col].astype(float).to_numpy(), 1e-6, 1.0 - 1e-6)

    # 1. 的中率（予測1位の馬が実際に1着になったレース割合）
    top1_df = eval_df[eval_df["_pred_rank"] == 1]
    n_races = int(len(top1_df))
    top1_hit_count = int(top1_df[target_col].sum())
    top1_accuracy = float(top1_hit_count / n_races) if n_races > 0 else float("nan")

    # 参考：予測1位の3着以内率、予測上位3頭に1着が含まれるレース割合
    top1_place_rate = (
        float((pd.to_numeric(top1_df["finish_position"], errors="coerce") <= 3).mean())
        if "finish_position" in top1_df.columns and n_races > 0
        else None
    )
    top3_df = eval_df[eval_df["_pred_rank"] <= 3]
    top3_cover_rate = float(top3_df.groupby(race_id_col)[target_col].max().mean()) if n_races > 0 else None

    # 2. Log Loss / Brier Score / ROC-AUC
    metrics: dict[str, Any] = {
        "evaluated_rows": int(len(eval_df)),
        "evaluated_races": n_races,
        "base_win_rate": round(float(y_true.mean()), 5),
        "top1_hit_count": top1_hit_count,
        "top1_accuracy": round(top1_accuracy, 5),
        "top1_place_rate": round(top1_place_rate, 5) if top1_place_rate is not None else None,
        "top3_winner_cover_rate": round(top3_cover_rate, 5) if top3_cover_rate is not None else None,
        "log_loss": round(float(log_loss(y_true, y_prob)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5) if len(np.unique(y_true)) == 2 else None,
    }

    # 生確率（正規化前）の Log Loss / Brier Score も参考記録
    if raw_prob_col in eval_df.columns and eval_df[raw_prob_col].notna().all():
        y_raw = np.clip(eval_df[raw_prob_col].astype(float).to_numpy(), 1e-6, 1.0 - 1e-6)
        metrics["raw_log_loss"] = round(float(log_loss(y_true, y_raw)), 5)
        metrics["raw_brier_score"] = round(float(brier_score_loss(y_true, y_raw)), 5)

    # 3. 校正状況 (ECE & ビン別テーブル)
    cal_df, ece = compute_calibration_table(y_true, y_prob, n_bins=10)
    metrics["ece"] = round(ece, 5)

    # 4. 単勝回収率の検証（オッズが有効なレコードが存在する場合のみ）
    roi_summary: dict[str, Any] = {"odds_available": False}
    if odds_col in eval_df.columns:
        odds_valid = eval_df[eval_df[odds_col].notna() & (eval_df[odds_col] >= 1.0)].copy()
        if not odds_valid.empty:
            roi_summary["odds_available"] = True
            roi_summary["note"] = (
                "単勝オッズは予測特徴量から完全除外しており、評価シミュレーション専用です。"
                "過去CSVの確定オッズを用いているため、実運用では締切前のオッズ変動に留意が必要です。"
            )
            # 戦略A: 予測1位を全レース100円ずつ購入
            t1_odds = odds_valid[odds_valid["_pred_rank"] == 1]
            t1_bets = int(len(t1_odds))
            t1_return = float((t1_odds[target_col] * t1_odds[odds_col] * 100.0).sum())
            t1_cost = float(t1_bets * 100.0)
            roi_summary["top1_flat_bet"] = {
                "bets": t1_bets,
                "hits": int(t1_odds[target_col].sum()),
                "hit_rate": round(float(t1_odds[target_col].mean()), 5) if t1_bets > 0 else 0.0,
                "total_cost_yen": int(t1_cost),
                "total_return_yen": int(round(t1_return)),
                "roi_pct": round(float(t1_return / t1_cost * 100.0), 2) if t1_cost > 0 else 0.0,
            }

            # 戦略B: 期待値フィルタ (predicted_win_prob * win_odds >= threshold) かつ予測上位馬
            ev_results = []
            ev_series = odds_valid[prob_col] * odds_valid[odds_col]
            for thr in (1.0, 1.1, 1.2):
                sub = odds_valid[(odds_valid["_pred_rank"] == 1) & (ev_series >= thr)]
                bets = int(len(sub))
                if bets > 0:
                    ret = float((sub[target_col] * sub[odds_col] * 100.0).sum())
                    cost = float(bets * 100.0)
                    ev_results.append(
                        {
                            "strategy": f"予測1位 かつ 期待値>={thr:.1f}",
                            "bets": bets,
                            "hits": int(sub[target_col].sum()),
                            "hit_rate": round(float(sub[target_col].mean()), 5),
                            "roi_pct": round(float(ret / cost * 100.0), 2),
                        }
                    )
                else:
                    ev_results.append(
                        {
                            "strategy": f"予測1位 かつ 期待値>={thr:.1f}",
                            "bets": 0,
                            "hits": 0,
                            "hit_rate": 0.0,
                            "roi_pct": 0.0,
                        }
                    )
            roi_summary["expected_value_strategies"] = ev_results

            # 参考比較: 単勝1番人気（市場ベースライン）の的中率と回収率
            if "popularity" in odds_valid.columns and odds_valid["popularity"].notna().any():
                pop1 = odds_valid[odds_valid["popularity"] == 1]
                if not pop1.empty:
                    p1_bets = int(len(pop1))
                    p1_ret = float((pop1[target_col] * pop1[odds_col] * 100.0).sum())
                    roi_summary["market_favorite_baseline"] = {
                        "bets": p1_bets,
                        "hit_rate": round(float(pop1[target_col].mean()), 5),
                        "roi_pct": round(float(p1_ret / (p1_bets * 100.0) * 100.0), 2),
                    }

    return {
        "metrics": metrics,
        "calibration": cal_df.to_dict(orient="records"),
        "roi": roi_summary,
    }


def save_evaluation_report(report: dict[str, Any], path: Path) -> Path:
    """評価レポートをJSONとして保存する."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
