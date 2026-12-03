"""STEP 5 & 7: レース予測および SHAP による予測理由・自然な日本語解説生成モジュール.

データ取得処理と完全に分離し、特徴量付きレースデータと学習済みモデルを受け取って、
推定勝率・予測順位・総合評価スコア・SHAP寄与度・自然な日本語解説文を出力する。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import FEATURE_LABELS_JA
from src.model_training import attach_predictions, prepare_model_matrix


def _extract_positive_shap_matrix(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """SHAP バージョン差異を吸収し、クラス1（1着予測）の 2D SHAP 行列と基準値を返す."""
    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        shap_mat = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            shap_mat = arr[:, :, -1]
        else:
            shap_mat = arr

    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, tuple, np.ndarray)):
        base_value = float(np.asarray(exp_val).ravel()[-1])
    else:
        base_value = float(exp_val)
    return shap_mat, base_value


def _format_feature_value(col: str, val: Any) -> str:
    """特徴量の値をユーザー向けの読みやすい文字列に整形する."""
    if pd.isna(val):
        return "欠損"
    if isinstance(val, (float, np.floating, int, np.integer)):
        fv = float(val)
        if col.endswith("_rate") or col.endswith("_ratio") or col.endswith("_pct"):
            return f"{fv * 100:.1f}%"
        if col == "is_long_layoff":
            return "長期休養明け" if fv >= 0.5 else "通常間隔"
        if col == "days_since_last_race":
            return f"{int(round(fv))}日"
        if col in {"distance", "num_runners", "horse_weight", "horse_weight_diff"} or col.endswith("_runs") or col.endswith("_count"):
            return f"{int(round(fv))}"
        return f"{fv:.2f}"
    return str(val)


def _describe_single_factor(
    col: str,
    raw_val: Any,
    is_positive: bool,
    horse_row: pd.Series,
) -> str:
    """1つの特徴量とSHAP方向を、友人にそのまま説明できる自然な日本語フレーズに変換する."""
    jockey = str(horse_row.get("jockey_name") or "鞍上")
    trainer = str(horse_row.get("trainer_name") or "担当厩舎")
    venue = str(horse_row.get("venue") or "当競馬場")
    surface = str(horse_row.get("surface") or "今回馬場")
    style = str(horse_row.get("running_style") or "不明")
    pace = str(horse_row.get("expected_pace") or "ミドル")
    val_str = _format_feature_value(col, raw_val)
    label = FEATURE_LABELS_JA.get(col, col)

    if pd.isna(raw_val):
        if is_positive:
            return f"{label}のデータはまだ少ないものの、未知の魅力としてプラスに評価されていること"
        return f"{label}の過去実績データが少なく、不確定要素があること"

    fv = float(raw_val) if isinstance(raw_val, (int, float, np.integer, np.floating)) else None

    # G. レース内相対評価（メンバー構成の中での相対優位性）
    if col.startswith("rel_z_") and fv is not None:
        base_col = col[len("rel_z_"):]
        base_label = FEATURE_LABELS_JA.get(base_col, label)
        if is_positive:
            return f"今回の出走メンバーの中で「{base_label}」が平均を大きく上回っていること（メンバー内偏差 {fv:+.2f}）"
        return f"今回の出走メンバーと比べると「{base_label}」が見劣りすること（メンバー内偏差 {fv:+.2f}）"
    if col.startswith("rel_diffbest_") and fv is not None:
        base_col = col[len("rel_diffbest_"):]
        base_label = FEATURE_LABELS_JA.get(base_col, label)
        if is_positive:
            if abs(fv) < 1e-6:
                return f"今回の出走メンバーの中で「{base_label}」がトップクラス（最上位）であること"
            return f"今回のメンバー最上位馬と比べても「{base_label}」で遜色ない水準にあること"
        return f"メンバー最上位馬と比べると「{base_label}」でやや差をつけられていること"
    if col.startswith("rel_rank_") and fv is not None:
        base_col = col[len("rel_rank_"):]
        base_label = FEATURE_LABELS_JA.get(base_col, label)
        if is_positive:
            return f"「{base_label}」がメンバー内上位（上位{fv*100:.0f}%圏）に入っていること"
        return f"「{base_label}」がメンバー内では下位寄り（上位{fv*100:.0f}%位置）であること"

    # A. 馬の能力
    if col == "horse_last1_finish_pos" and fv is not None:
        if is_positive:
            return f"前走で{int(round(fv))}着としっかり結果を出しており、近況の調子が良さそうなこと"
        return f"前走が{int(round(fv))}着と振るわなかったこと"
    if col in {"horse_last3_avg_finish_pos", "horse_last5_avg_finish_pos"} and fv is not None:
        n = "3" if "last3" in col else "5"
        if is_positive:
            return f"直近{n}走の平均着順が{fv:.1f}着と安定して上位に絡めていること"
        return f"直近{n}走の平均着順が{fv:.1f}着とやや伸び悩んでいること"
    if col in {"horse_last3_avg_finish_pct", "horse_last5_avg_finish_pct"} and fv is not None:
        n = "3" if "last3" in col else "5"
        if is_positive:
            return f"直近{n}走は常に上位{fv*100:.0f}%圏内でゴールしており、大崩れしない安定感があること"
        return f"直近{n}走は馬群の中団より後ろ（上位{fv*100:.0f}%位置）に沈むレースが続いていること"
    if col in {"horse_last1_margin_sec", "horse_last3_avg_margin_sec", "horse_last5_avg_margin_sec"} and fv is not None:
        span = "前走" if "last1" in col else ("直近3走" if "last3" in col else "直近5走")
        if is_positive:
            return f"{span}の勝ち馬との差が{fv:.2f}秒と僅差で善戦していること"
        return f"{span}で勝ち馬から平均{fv:.2f}秒ほど離されていること"
    if col in {"horse_last3_avg_last3f", "horse_last5_avg_last3f"} and fv is not None:
        n = "3" if "last3" in col else "5"
        if is_positive:
            return f"直近{n}走の上がり3ハロン平均が{fv:.1f}秒と終いの脚がしっかりしていること"
        return f"直近{n}走の上がり3ハロン平均が{fv:.1f}秒と末脚のキレにやや課題があること"
    if col in {"horse_last1_last3f_rank", "horse_last3_avg_last3f_rank", "horse_last5_avg_last3f_rank"} and fv is not None:
        span = "前走" if "last1" in col else ("直近3走" if "last3" in col else "直近5走")
        if is_positive:
            return f"{span}の上がり3ハロン順位が平均{fv:.1f}位と直線で鋭く伸びる決め手があること"
        return f"{span}の上がり3ハロン順位が平均{fv:.1f}位と決め手勝負ではやや見劣ること"
    if col == "horse_best_finish_pos" and fv is not None:
        if is_positive:
            return f"過去に{int(round(fv))}着の実績があり、このクラスで通用する能力を示していること"
        return f"これまでの最高着順が{int(round(fv))}着とまだ上位入線の実績が薄いこと"
    if col in {"horse_win_rate", "horse_top3_rate"} and fv is not None:
        kind = "勝率" if col == "horse_win_rate" else "複勝率"
        if is_positive:
            return f"これまでの通算{kind}が{fv*100:.1f}%と高い実績を持っていること"
        return f"これまでの通算{kind}が{fv*100:.1f}%とやや控えめなこと"
    if col in {"horse_recent_trend_pos", "horse_recent_trend_margin"} and fv is not None:
        if is_positive:
            return "ここ数走にかけて成績が上向き傾向にあること"
        return "直近にかけて着順・着差がやや下降気味に見えること"

    # B. スピード能力
    if col in {"horse_last1_speed_index", "horse_last3_avg_speed_index", "horse_last5_avg_speed_index", "horse_best_speed_index"} and fv is not None:
        if is_positive:
            return f"競馬場や馬場状態を補正したスピード指数が{fv:.1f}と高い時計の裏付けがあること"
        return f"馬場・距離補正後のスピード指数が{fv:.1f}と持ち時計面でやや見劣ること"
    if col in {"horse_last3_avg_time_diff_vs_std", "horse_same_venue_dist_avg_time_diff"} and fv is not None:
        if is_positive:
            return f"同条件の基準タイム比較で優秀な時計（基準差{fv:+.2f}秒）を出していること"
        return f"同条件の基準タイム比較ではやや時計がかかっている（基準差{fv:+.2f}秒）こと"

    # C. コース・距離適性
    if col == "horse_surface_runs" and fv is not None:
        if fv == 0:
            if is_positive:
                return f"{surface}戦への初挑戦（他場・芝からの転入など）が新鮮味・格上感としてプラス評価されていること"
            return f"{surface}戦の出走経験がなく、馬場適性が未知数なこと"
        return (
            f"{surface}戦で{int(round(fv))}戦の経験があること"
            if is_positive
            else f"{surface}戦でのキャリア（{int(round(fv))}戦）がややプラスに働きにくいこと"
        )
    if col in {
        "horse_dist_bucket_win_rate", "horse_dist_bucket_top3_rate",
        "horse_surface_win_rate", "horse_surface_top3_rate",
        "horse_venue_win_rate", "horse_venue_top3_rate",
        "horse_turn_win_rate", "horse_turn_top3_rate",
        "horse_track_cond_win_rate", "horse_track_cond_top3_rate",
    } and fv is not None:
        if is_positive:
            return f"{label}が{fv*100:.1f}%と今回の条件への適性が高いこと"
        return f"{label}が{fv*100:.1f}%と今回条件での実績がやや物足りないこと"

    # D. 脚質・展開
    if col in {"horse_past_early_pos_ratio", "horse_past_late_pos_ratio", "horse_past_front2_rate"} and fv is not None:
        if is_positive:
            return f"スタートから好位（通過位置{fv*100:.0f}%前後）につけられる先行力があること"
        return f"道中の位置取りが後ろになりやすく（通過位置{fv*100:.0f}%前後）、展開待ちになりやすいこと"
    if col == "pace_style_compatibility" and fv is not None:
        if is_positive:
            return f"想定される{pace}ペースと自身の{style}脚質の相性が良いこと"
        return f"想定される{pace}ペースに対して{style}脚質は展開面でやや厳しくなりやすいこと"

    # E. 馬体重・コンディション
    if col == "horse_weight" and fv is not None:
        if is_positive:
            return f"馬体重が{int(round(fv))}kgとしっかりした馬格がありパワー勝負に向くこと"
        return f"馬体重が{int(round(fv))}kgとメンバー中ではやや小柄（または馬体面のバランスが割引）なこと"
    if col in {"horse_weight_diff", "horse_weight_diff_rate", "horse_weight_diff_from_avg"} and fv is not None:
        if is_positive:
            return f"馬体重の増減（{val_str}）が好気配の範囲に収まっていること"
        return f"前走や過去平均からの馬体重変動（{val_str}）がやや大きく、仕上がり面に注意が必要なこと"
    if col in {"days_since_last_race", "is_long_layoff"} and fv is not None:
        if is_positive:
            return f"前走からの出走間隔（{val_str}）がちょうど良いローテーションであること"
        return f"前走からの間隔（{val_str}）がやや詰まり気味、または久々の実戦で状態面に不安があること"

    # F. 騎手・調教師
    if col in {"jockey_venue_win_rate", "jockey_venue_top3_rate"} and fv is not None:
        kind = "勝率" if "win_rate" in col else "複勝率"
        if is_positive:
            return f"鞍上の{jockey}騎手が{venue}競馬場で{kind}{fv*100:.1f}%と抜群の相性を誇っていること"
        return f"{jockey}騎手の{venue}競馬場での{kind}（{fv*100:.1f}%）がやや控えめなこと"
    if col in {"jockey_past_win_rate", "jockey_past_top3_rate", "jockey_dist_win_rate", "jockey_dist_top3_rate"} and fv is not None:
        if is_positive:
            return f"騎乗する{jockey}騎手の過去成績（{label} {fv*100:.1f}%）が心強いこと"
        return f"騎乗する{jockey}騎手の実績（{label} {fv*100:.1f}%）が上位人気馬の鞍上と比べるとやや見劣ること"
    if col in {"trainer_past_win_rate", "trainer_past_top3_rate"} and fv is not None:
        kind = "勝率" if "win_rate" in col else "複勝率"
        if is_positive:
            return f"{trainer}厩舎の通算{kind}が{fv*100:.1f}%と高く、仕上げ・厩舎力に信頼が置けること"
        return f"{trainer}厩舎の通算{kind}（{fv*100:.1f}%）がやや物足りないこと"
    if col in {"jockey_horse_past_win_rate", "jockey_horse_past_top3_rate"} and fv is not None:
        if is_positive:
            return f"{jockey}騎手とこの馬のコンビ実績（{fv*100:.1f}%）が良好なこと"
        return f"{jockey}騎手との過去コンビ実績（{fv*100:.1f}%）がもう一歩なこと"

    # 基本条件（斤量・距離・年齢・馬番・頭数など）
    if col == "weight_carried_diff_from_prev" and fv is not None:
        if is_positive:
            return f"前走から斤量が{fv:+.1f}kg変化した点が有利に働いていること"
        return f"前走からの斤量変化（{fv:+.1f}kg）がややマイナス材料として見られていること"
    if col in {"jockey_venue_runs", "jockey_past_runs", "jockey_dist_runs"} and fv is not None:
        if is_positive:
            return f"鞍上の{jockey}騎手はこの条件での騎乗経験（{int(round(fv))}回）が豊富でコースを熟知していること"
        return f"騎乗実績が多い人気騎手（{int(round(fv))}回騎乗）ゆえ、レースで他馬のマークが厳しくなりやすい面があること"
    if col in {"trainer_past_runs"} and fv is not None:
        if is_positive:
            return f"{trainer}厩舎は出走実績（{int(round(fv))}戦）が豊富で経験値が高いこと"
        return f"{trainer}厩舎の出走傾向から、この条件ではやや慎重に見る必要があること"
    if col == "distance" and fv is not None:
        if is_positive:
            return f"今回の距離（{int(round(fv))}m）がこの馬の持ち味を出しやすい条件であること"
        return f"今回の距離（{int(round(fv))}m）はスタミナや折り合い面でやや試練となりやすいこと"
    if col == "age" and fv is not None:
        if is_positive:
            return f"{int(round(fv))}歳という年齢面が成長力・勢いの面で好材料なこと"
        return f"{int(round(fv))}歳という年齢面がわずかにマイナス評価となっていること"
    if col == "num_runners" and fv is not None:
        if is_positive:
            return f"{int(round(fv))}頭立てのレース規模が力を出しやすいこと"
        return f"{int(round(fv))}頭立てと頭数が多く、紛れや進路取りのリスクがあること"

    # 汎用フォールバック
    if is_positive:
        return f"{label}（{val_str}）が好材料としてプラスに評価されていること"
    return f"{label}（{val_str}）がやや割り引き材料となっていること"


def generate_horse_narrative(
    horse_row: pd.Series,
    detail_df: pd.DataFrame,
) -> str:
    """1頭分の SHAP 分析結果から、友人にそのまま説明できる自然な日本語解説文を生成する."""
    rank = int(horse_row.get("predicted_rank", 0) or 0)
    h_num = int(horse_row["horse_number"]) if pd.notna(horse_row.get("horse_number")) else 0
    h_name = str(horse_row.get("horse_name") or "この馬")
    prob = float(horse_row.get("predicted_win_prob", 0.0) or 0.0)
    score = float(horse_row.get("composite_score", 50.0) or 50.0)
    style = str(horse_row.get("running_style") or "不明")
    pace = str(horse_row.get("expected_pace") or "ミドル")

    # 導入文（順位に応じた評価トーン）
    if rank == 1:
        intro = f"今回いちばん高く評価したい本命候補が **{h_num}番 {h_name}**（推定勝率 {prob*100:.1f}% / 総合スコア {score:.1f}）です。"
    elif rank in (2, 3):
        role = "対抗候補" if rank == 2 else "有力な単穴候補"
        intro = f"本命に迫る{role}として注目したいのが **{h_num}番 {h_name}**（推定勝率 {prob*100:.1f}% / 総合スコア {score:.1f}）です。"
    elif rank in (4, 5):
        intro = f"展開次第で馬券圏内に食い込む連下・ヒモ候補が **{h_num}番 {h_name}**（推定勝率 {prob*100:.1f}% / 総合スコア {score:.1f}）です。"
    else:
        intro = f"**{h_num}番 {h_name}**（予測{rank}位 / 推定勝率 {prob*100:.1f}%）は、今回のメンバー構成ではやや評価控えめです。"

    # プラス要因（上位3件、重複トピックを避けつつ文章化）
    pos_rows = detail_df[detail_df["shap_value"] > 0.02].sort_values("shap_value", ascending=False).head(3)
    neg_rows = detail_df[detail_df["shap_value"] < -0.02].sort_values("shap_value", ascending=True).head(2)

    pos_phrases = [
        _describe_single_factor(str(r["feature"]), horse_row.get(str(r["feature"]), np.nan), True, horse_row)
        for _, r in pos_rows.iterrows()
    ]
    neg_phrases = [
        _describe_single_factor(str(r["feature"]), horse_row.get(str(r["feature"]), np.nan), False, horse_row)
        for _, r in neg_rows.iterrows()
    ]

    parts = [intro]

    if len(pos_phrases) == 1:
        parts.append(f"推せる最大の理由は、{pos_phrases[0]}です。")
    elif len(pos_phrases) == 2:
        parts.append(f"推せるポイントは、まず{pos_phrases[0]}、さらに{pos_phrases[1]}です。")
    elif len(pos_phrases) >= 3:
        parts.append(
            f"特に大きな強みは、{pos_phrases[0]}、そして{pos_phrases[1]}です。加えて、{pos_phrases[2]}も追い風になっています。"
        )
    else:
        parts.append("突出したプラス材料は見当たりませんが、極端な弱点も少ないタイプです。")

    if len(neg_phrases) == 1:
        parts.append(f"一方で気になる点として、{neg_phrases[0]}には少し注意が必要です。")
    elif len(neg_phrases) >= 2:
        parts.append(f"一方で注意点として、{neg_phrases[0]}や、{neg_phrases[1]}は頭に入れておきたいところです。")
    else:
        parts.append("目立ったマイナス要因は少なく、減点材料の少なさも魅力です。")

    # 脚質・展開のひと言補足
    if style != "不明":
        parts.append(f"脚質は「{style}」タイプで、今回の想定ペース（{pace}）の中で自分の形に持ち込めるかがカギになります。")

    return "".join(parts)


def build_horse_reason_summary(
    horse_row: pd.Series,
    shap_values_row: np.ndarray,
    feature_cols: list[str],
    top_k: int = 3,
) -> tuple[str, str, pd.DataFrame, str]:
    """1頭分の SHAP 寄与度から日本語の要約・詳細テーブル・わかりやすい解説文章を作成する."""
    records = []
    for col, sv in zip(feature_cols, shap_values_row):
        val = horse_row.get(col, np.nan)
        label = FEATURE_LABELS_JA.get(col, col)
        val_str = _format_feature_value(col, val)
        direction = "プラス評価" if sv >= 0 else "マイナス評価"
        records.append(
            {
                "feature": col,
                "feature_ja": label,
                "value": val_str,
                "shap_value": float(sv),
                "abs_shap": float(abs(sv)),
                "direction": direction,
                "reason_text": f"{label} ({val_str}): {direction} ({sv:+.3f})",
            }
        )

    detail_df = pd.DataFrame(records).sort_values("abs_shap", ascending=False, ignore_index=True)

    pos_df = detail_df[detail_df["shap_value"] > 0.01].sort_values("shap_value", ascending=False).head(top_k)
    neg_df = detail_df[detail_df["shap_value"] < -0.01].sort_values("shap_value", ascending=True).head(top_k)

    pos_text = " / ".join(pos_df["reason_text"].tolist()) if not pos_df.empty else "顕著なプラス要因なし"
    neg_text = " / ".join(neg_df["reason_text"].tolist()) if not neg_df.empty else "顕著なマイナス要因なし"
    narrative = generate_horse_narrative(horse_row, detail_df)
    return pos_text, neg_text, detail_df, narrative


def predict_race_with_explanations(
    race_df: pd.DataFrame,
    model_artifact: dict[str, Any],
    include_shap: bool = True,
    top_k_reasons: int = 3,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], float | None]:
    """対象レースの出走馬について勝率予測・順位・総合スコア・SHAP理由・日本語解説文を一括算出する."""
    if race_df.empty:
        raise ValueError("予測対象のレースデータが空です。")

    model = model_artifact["model"]
    feature_cols: list[str] = model_artifact["feature_cols"]
    categorical_cols: list[str] = model_artifact["categorical_cols"]
    category_maps: dict[str, list[str]] = model_artifact["category_maps"]
    model_type = model_artifact.get("model_type", "binary")
    norm_method = model_artifact.get("norm_method", "proportional")

    pred_df = attach_predictions(
        race_df,
        model=model,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        category_maps=category_maps,
        model_type=model_type,
        norm_method=norm_method,
        top3_model=model_artifact.get("top3_model"),
    )

    shap_details: dict[str, pd.DataFrame] = {}
    base_value: float | None = None

    if include_shap:
        X, _ = prepare_model_matrix(
            pred_df,
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            category_maps=category_maps,
        )
        shap_target = getattr(model, "booster_", model)
        explainer = shap.TreeExplainer(shap_target)
        shap_mat, base_value = _extract_positive_shap_matrix(explainer, X)

        pos_reasons: list[str] = []
        neg_reasons: list[str] = []
        narratives: list[str] = []
        for idx, (_, row) in enumerate(pred_df.iterrows()):
            pos_txt, neg_txt, detail_df, narrative = build_horse_reason_summary(
                horse_row=row,
                shap_values_row=shap_mat[idx],
                feature_cols=feature_cols,
                top_k=top_k_reasons,
            )
            pos_reasons.append(pos_txt)
            neg_reasons.append(neg_txt)
            narratives.append(narrative)
            h_num = int(row["horse_number"]) if pd.notna(row.get("horse_number")) else idx + 1
            key = f"{h_num}番 {row.get('horse_name', '')}"
            shap_details[key] = detail_df

        pred_df["positive_reasons"] = pos_reasons
        pred_df["negative_reasons"] = neg_reasons
        pred_df["explanation_text"] = narratives
    else:
        pred_df["positive_reasons"] = ""
        pred_df["negative_reasons"] = ""
        pred_df["explanation_text"] = ""

    pred_df = pred_df.sort_values(
        by=["predicted_rank", "horse_number"],
        ascending=[True, True],
    ).reset_index(drop=True)
    return pred_df, shap_details, base_value


def get_horse_past_runs(
    full_df: pd.DataFrame,
    horse_name: str | None = None,
    horse_id: str | None = None,
    before_date: str | None = None,
    limit: int = 5,
) -> pd.DataFrame:
    """指定馬の過去3〜5走（または指定件数）の競走成績を取得する."""
    sub = full_df
    if horse_id and "horse_id" in sub.columns:
        sub = sub[sub["horse_id"].astype(str) == str(horse_id)]
    elif horse_name and "horse_name" in sub.columns:
        sub = sub[sub["horse_name"].astype(str) == str(horse_name)]
    else:
        return pd.DataFrame()

    if before_date:
        sub = sub[sub["race_date"].astype(str) < str(before_date)]

    sub = sub.sort_values(["race_date", "race_id"], ascending=[False, False])
    if limit > 0:
        sub = sub.head(limit)
    return sub.reset_index(drop=True)
