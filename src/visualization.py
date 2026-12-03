"""STEP 7 & 8: Plotly によるデータ分析・モデル評価・SHAP予測理由可視化モジュール."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_missing_values(missing_df: pd.DataFrame) -> go.Figure:
    """欠損件数・欠損率の横棒グラフを作成する."""
    sub = missing_df[missing_df["missing_count"] > 0].sort_values("missing_rate", ascending=True)
    if sub.empty:
        fig = go.Figure()
        fig.add_annotation(text="欠損データはありません", showarrow=False, font=dict(size=16))
        fig.update_layout(height=260)
        return fig

    fig = px.bar(
        sub,
        x="missing_rate",
        y="column",
        orientation="h",
        text=sub.apply(lambda r: f"{int(r['missing_count']):,}件 ({r['missing_rate']*100:.2f}%)", axis=1),
        title="列別の欠損率・欠損件数",
        labels={"missing_rate": "欠損率", "column": "カラム名"},
    )
    fig.update_layout(
        xaxis_tickformat=".1%",
        height=max(320, 28 * len(sub)),
        margin=dict(l=20, r=40, t=50, b=30),
    )
    return fig


def plot_horse_weight_trend(history_df: pd.DataFrame, horse_name: str) -> go.Figure:
    """競走馬の馬体重推移折れ線グラフを作成する."""
    df = history_df.sort_values("race_date").dropna(subset=["horse_weight"])
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(text="馬体重データがありません", showarrow=False)
        return fig

    fig.add_trace(
        go.Scatter(
            x=df["race_date"],
            y=df["horse_weight"],
            mode="lines+markers+text",
            text=df["horse_weight"].map(lambda v: f"{int(v)}"),
            textposition="top center",
            name="馬体重(kg)",
            customdata=df[["venue", "distance", "finish_position", "horse_weight_diff"]].values,
            hovertemplate=(
                "日付: %{x}<br>馬体重: %{y:.0f}kg (増減: %{customdata[3]:+.0f}kg)"
                "<br>場/距離: %{customdata[0]} %{customdata[1]}m<br>着順: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"{horse_name}：馬体重の推移",
        xaxis_title="開催日",
        yaxis_title="馬体重 (kg)",
        height=350,
    )
    return fig


def plot_horse_time_and_last3f(history_df: pd.DataFrame, horse_name: str) -> tuple[go.Figure, go.Figure]:
    """競走馬の走破タイム推移および上がり3ハロン推移の2グラフを作成する."""
    df = history_df.sort_values("race_date").copy()

    # 1. 走破タイム（距離違いもホバーで確認可能）
    df_time = df.dropna(subset=["finish_time_sec"])
    fig_time = go.Figure()
    if not df_time.empty:
        labels = df_time["race_date"].astype(str) + "<br>" + df_time["surface"].astype(str) + df_time["distance"].astype(int).astype(str) + "m"
        fig_time.add_trace(
            go.Scatter(
                x=labels,
                y=df_time["finish_time_sec"],
                mode="lines+markers",
                name="走破タイム(秒)",
                customdata=df_time[["venue", "track_condition", "finish_position", "margin_sec"]].values,
                hovertemplate=(
                    "%{x}<br>タイム: %{y:.1f}秒 (着差: %{customdata[3]}秒)"
                    "<br>競馬場: %{customdata[0]} / 馬場: %{customdata[1]}<br>着順: %{customdata[2]}<extra></extra>"
                ),
            )
        )
    fig_time.update_layout(
        title=f"{horse_name}：走破タイムの推移",
        xaxis_title="レース（日付・条件）",
        yaxis_title="走破タイム (秒)",
        height=350,
    )

    # 2. 上がり3ハロン推移
    df_3f = df.dropna(subset=["last_3f_sec"])
    fig_3f = go.Figure()
    if not df_3f.empty:
        fig_3f.add_trace(
            go.Scatter(
                x=df_3f["race_date"],
                y=df_3f["last_3f_sec"],
                mode="lines+markers+text",
                text=df_3f["last_3f_sec"].map(lambda v: f"{v:.1f}"),
                textposition="top center",
                name="上がり3F(秒)",
                line=dict(color="#E67E22"),
                customdata=df_3f[["venue", "surface", "distance", "finish_position"]].values,
                hovertemplate=(
                    "日付: %{x}<br>上がり3F: %{y:.1f}秒"
                    "<br>条件: %{customdata[0]} %{customdata[1]}%{customdata[2]}m<br>着順: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig_3f.update_layout(
        title=f"{horse_name}：上がり3ハロンの推移（低いほど速い）",
        xaxis_title="開催日",
        yaxis_title="上がり3ハロン (秒)",
        yaxis=dict(autorange="reversed"),
        height=350,
    )
    return fig_time, fig_3f


def plot_calibration_curve(calibration_records: list[dict[str, Any]]) -> go.Figure:
    """予測勝率のキャリブレーション（校正）曲線を作成する."""
    cal_df = pd.DataFrame(calibration_records)
    fig = go.Figure()
    if cal_df.empty:
        fig.add_annotation(text="校正データがありません", showarrow=False)
        return fig

    max_v = max(float(cal_df["mean_predicted_prob"].max()), float(cal_df["actual_win_rate"].max()), 0.25)
    fig.add_trace(
        go.Scatter(
            x=[0, max_v],
            y=[0, max_v],
            mode="lines",
            name="完全校正線 (y = x)",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cal_df["mean_predicted_prob"],
            y=cal_df["actual_win_rate"],
            mode="lines+markers",
            name="モデル実測勝率",
            marker=dict(size=9, color="#1f77b4"),
            customdata=cal_df[["count", "prob_low", "prob_high"]].values,
            hovertemplate=(
                "予測勝率平均: %{x:.2%}<br>実測勝率: %{y:.2%}"
                "<br>サンプル数: %{customdata[0]:,}頭 (区間: %{customdata[1]:.2%}〜%{customdata[2]:.2%})<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="予測勝率の校正状況（キャリブレーション曲線）",
        xaxis_title="平均予測勝率",
        yaxis_title="実際の勝率",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=400,
    )
    return fig


def plot_feature_importance(importance_records: list[dict[str, Any]], top_n: int = 20) -> go.Figure:
    """LightGBM の Gain ベース特徴量重要度横棒グラフを作成する."""
    imp_df = pd.DataFrame(importance_records).head(top_n).sort_values("importance_gain_pct", ascending=True)
    fig = px.bar(
        imp_df,
        x="importance_gain_pct",
        y="feature_ja",
        orientation="h",
        text=imp_df["importance_gain_pct"].map(lambda v: f"{v:.2f}%"),
        title=f"特徴量重要度 上位{top_n} (Gain寄与率)",
        labels={"importance_gain_pct": "寄与率 (%)", "feature_ja": "特徴量"},
    )
    fig.update_layout(height=max(420, 24 * len(imp_df)), margin=dict(l=20, r=40, t=50, b=30))
    return fig


def plot_race_win_probabilities(pred_df: pd.DataFrame) -> go.Figure:
    """対象レースにおける各馬の推定勝率（合計100%）を比較する横棒グラフを作成する."""
    df = pred_df.sort_values("predicted_win_prob", ascending=True).copy()
    df["label"] = (
        df["horse_number"].astype(int).astype(str)
        + "番 "
        + df["horse_name"].astype(str)
        + " ("
        + df["running_style"].fillna("不明").astype(str)
        + ")"
    )
    fig = px.bar(
        df,
        x="predicted_win_prob",
        y="label",
        orientation="h",
        color="composite_score",
        color_continuous_scale="Blues",
        text=df["predicted_win_prob"].map(lambda p: f"{p*100:.1f}%"),
        title="各出走馬の推定勝率（レース内合計100%正規化）",
        labels={
            "predicted_win_prob": "推定勝率",
            "label": "出走馬（脚質）",
            "composite_score": "総合スコア",
        },
    )
    fig.update_layout(
        xaxis_tickformat=".0%",
        height=max(360, 28 * len(df)),
        margin=dict(l=20, r=40, t=50, b=30),
    )
    return fig


def plot_horse_shap_contributions(
    shap_detail_df: pd.DataFrame,
    horse_label: str,
    top_n: int = 12,
) -> go.Figure:
    """特定の馬に対する SHAP 予測寄与度（プラス/マイナス要因）の横棒グラフを作成する."""
    sub = shap_detail_df.head(top_n).sort_values("shap_value", ascending=True).copy()
    sub["axis_label"] = sub["feature_ja"] + " [" + sub["value"] + "]"
    colors = ["#2E86C1" if v >= 0 else "#E74C3C" for v in sub["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=sub["shap_value"],
            y=sub["axis_label"],
            orientation="h",
            marker_color=colors,
            text=sub["shap_value"].map(lambda v: f"{v:+.3f}"),
            textposition="outside",
            hovertemplate="%{y}<br>SHAP寄与度: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="black")
    fig.update_layout(
        title=f"{horse_label}：SHAP 予測理由（青=プラス評価 / 赤=マイナス評価）",
        xaxis_title="SHAP寄与度（対数オッズ空間）",
        yaxis_title="",
        height=max(380, 30 * len(sub)),
        margin=dict(l=20, r=50, t=50, b=30),
    )
    return fig


def plot_running_style_stats(df: pd.DataFrame) -> go.Figure:
    """脚質分類ごとの出走頭数と勝率を可視化する."""
    valid = df.dropna(subset=["target_win"]).copy()
    stats = (
        valid.groupby("running_style", dropna=False)
        .agg(runs=("target_win", "count"), win_rate=("target_win", "mean"))
        .reset_index()
    )
    order = ["逃げ", "先行", "差し", "追込", "不明"]
    stats["order"] = stats["running_style"].map(lambda x: order.index(x) if x in order else 99)
    stats = stats.sort_values("order")

    fig = px.bar(
        stats,
        x="running_style",
        y="win_rate",
        text=stats.apply(lambda r: f"{r['win_rate']*100:.2f}%<br>({int(r['runs']):,}頭)", axis=1),
        title="推定脚質別の勝率と出走件数",
        labels={"running_style": "推定脚質", "win_rate": "実測勝率"},
    )
    fig.update_layout(yaxis_tickformat=".1%", height=360)
    return fig


def plot_odds_vs_probability(value_df: pd.DataFrame) -> go.Figure:
    """推定勝率 vs 単勝オッズの期待値マップ（EV=1.0 ライン付き）を作成する."""
    sub = value_df.dropna(subset=["win_odds", "predicted_win_prob"]).copy()
    fig = go.Figure()
    if sub.empty:
        fig.add_annotation(text="単勝オッズを入力すると期待値マップが表示されます", showarrow=False, font=dict(size=14))
        fig.update_layout(height=360)
        return fig

    # EV = 1.0 損益分岐カーブ (odds = 1 / prob)
    p_min = max(float(sub["predicted_win_prob"].min()) * 0.8, 0.01)
    p_max = min(float(sub["predicted_win_prob"].max()) * 1.15, 0.95)
    xs = [p_min + (p_max - p_min) * i / 80.0 for i in range(81)]
    max_odds_disp = max(float(sub["win_odds"].max()) * 1.15, 10.0)
    ys = [min(1.0 / x, max_odds_disp) for x in xs]

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="期待値 1.0 ライン（この線より上が妙味あり）",
            line=dict(dash="dash", color="#27AE60", width=2),
        )
    )

    colors = ["#27AE60" if (pd.notna(v) and v >= 1.0) else "#7F8C8D" for v in sub["win_ev"]]
    labels = sub.apply(lambda r: f"{int(r['horse_number'])}番 {r['horse_name']}", axis=1)
    fig.add_trace(
        go.Scatter(
            x=sub["predicted_win_prob"],
            y=sub["win_odds"],
            mode="markers+text",
            text=sub["horse_number"].map(lambda x: f"{int(x)}番"),
            textposition="top center",
            marker=dict(size=12, color=colors, line=dict(width=1, color="white")),
            name="出走馬",
            customdata=sub[["horse_name", "predicted_rank", "win_ev", "value_grade"]].values,
            hovertemplate=(
                "%{text} %{customdata[0]} (予測%{customdata[1]}位)<br>"
                "推定勝率: %{x:.1%}<br>単勝オッズ: %{y:.1f}倍<br>"
                "期待値(EV): %{customdata[2]:.2f} (%{customdata[3]})<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="推定勝率 × 単勝オッズ 期待値マップ（緑線より上＝期待値1.0超え）",
        xaxis_title="モデル推定勝率",
        yaxis_title="単勝オッズ (倍)",
        xaxis_tickformat=".0%",
        yaxis=dict(range=[0, max_odds_disp]),
        height=420,
    )
    return fig
