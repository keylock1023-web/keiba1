"""梅千代の南関東競馬（大井・川崎・船橋・浦和）AI勝率予測 & パドック連動買い目アプリ（iPhone / Streamlit Community Cloud 版）.

特徴:
- iPhone Safari の縦画面で見やすく操作しやすいモバイル優先レイアウト（サイドバー不要のタブ構成）
- pickle 非依存のポータブルモデル（.lgb.txt.gz + .json.gz）を読み込むためクラウド Linux 環境でも安定動作
- 勝負レース厚め配分・当日パドック気配（元気なし・暴れ・完全除外）の即時反映に対応
- Streamlit Secrets に APP_PASSWORD を設定すれば、自分専用のパスワードロックも可能
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

CLOUD_ROOT = Path(__file__).resolve().parent
if str(CLOUD_ROOT) not in sys.path:
    sys.path.insert(0, str(CLOUD_ROOT))

from src.betting import (
    BUDGET_MODE_OPTIONS,
    PADDOCK_STATUS_DEFAULT,
    PADDOCK_STATUS_OPTIONS,
    analyze_odds_and_value,
    assess_race_betting_quality,
    compute_grade_adjusted_budget,
    generate_betting_recommendations,
)
from src.cloud_model_loader import load_portable_nankan_model_and_stats
from src.nankan_parser import (
    NankanFetchError,
    build_live_race_features,
    fetch_nankan_all_odds,
    fetch_nankan_race_html,
    fetch_today_nankan_races,
    normalize_nankan_uma_shosai_url,
    parse_nankan_race_html,
)
from src.prediction import predict_race_with_explanations
from src.visualization import (
    plot_horse_shap_contributions,
    plot_odds_vs_probability,
    plot_race_win_probabilities,
)

PORTABLE_MODELS_DIR = CLOUD_ROOT / "models_portable"


@st.cache_resource(show_spinner="南関専用 AI モデル（116特徴量＋3着内モデル）を読み込み中...")
def _load_models() -> tuple[dict[str, Any], dict[str, Any]]:
    return load_portable_nankan_model_and_stats(PORTABLE_MODELS_DIR)


def _check_optional_password() -> bool:
    """Streamlit Secrets に APP_PASSWORD が設定されている場合のみ簡易ロックを有効化する."""
    try:
        secret_pw = st.secrets.get("APP_PASSWORD", "")
    except Exception:
        secret_pw = ""
    if not secret_pw:
        return True
    if st.session_state.get("_cloud_auth_ok"):
        return True
    st.title("🔒 梅千代の競馬予測アプリ ログイン")
    entered = st.text_input("合言葉（パスコード）を入力", type="password")
    if st.button("ログイン", type="primary", use_container_width=True):
        if entered == str(secret_pw):
            st.session_state["_cloud_auth_ok"] = True
            st.rerun()
        else:
            st.error("パスコードが一致しません。")
    return False


def _merge_odds_into_pred(pred_df: pd.DataFrame, odds_df: pd.DataFrame | None) -> pd.DataFrame:
    out = pred_df.copy()
    if odds_df is None or odds_df.empty:
        if "place_odds_low" not in out.columns:
            out["place_odds_low"] = float("nan")
        if "place_odds_high" not in out.columns:
            out["place_odds_high"] = float("nan")
        return out
    om = odds_df.set_index("horse_number")
    out["win_odds"] = out["horse_number"].astype(int).map(om["win_odds"]).combine_first(out.get("win_odds"))
    out["place_odds_low"] = out["horse_number"].astype(int).map(om["place_odds_low"])
    out["place_odds_high"] = out["horse_number"].astype(int).map(om["place_odds_high"])
    return out


def main() -> None:
    st.set_page_config(
        page_title="梅千代の南関競馬 AI予測 & 買い目",
        page_icon="🏇",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    if not _check_optional_password():
        return

    st.title("🏇 梅千代の南関競馬 AI予測 & 買い目")
    st.caption("v2.2 | 大井・川崎・船橋・浦和 4場専用（116特徴量＋直接3着内モデル / 2025年検証 AUC 0.825）")

    try:
        nk_artifact, ref_stats = _load_models()
    except Exception as exc:
        st.error(f"モデルの読み込みに失敗しました: {exc}")
        return

    # --- 開催中レースのワンタップ選択（URLコピペ不要） ---
    with st.container(border=True):
        if st.button("📅 南関公式から開催中レース一覧を取得（URL入力不要）", use_container_width=True):
            try:
                with st.spinner("南関公式から開催中レース一覧を取得中..."):
                    race_list = fetch_today_nankan_races()
                if race_list:
                    st.session_state["mobile_race_list"] = race_list
                    st.success(f"{len(race_list)} レースを取得しました！下から選んでください。")
                else:
                    st.warning("現在公開中のレースリンクが見つかりませんでした。下のURL欄へ直接貼り付けてください。")
            except Exception as exc_list:
                st.error(f"開催中レース一覧の取得エラー: {exc_list}")

        race_list = st.session_state.get("mobile_race_list")
        if race_list:
            labels = [r["label"] for r in race_list]
            sel_label = st.selectbox("開催中レースから選ぶ", options=labels, key="mobile_race_picker")
            picked = next(r for r in race_list if r["label"] == sel_label)
            if st.session_state.get("_last_picked_label") != sel_label:
                st.session_state["_last_picked_label"] = sel_label
                st.session_state["mobile_url_input"] = picked["url"]

        if "mobile_url_input" not in st.session_state:
            st.session_state["mobile_url_input"] = "https://www.nankankeiba.com/uma_shosai/2026120320130401.do"

        race_url = st.text_input(
            "南関東競馬 レースURL（スマホ版・出馬表・詳細・オッズURL・16桁ID どれでもOK）",
            key="mobile_url_input",
            placeholder="https://www.nankankeiba.com/uma_shosai/2026120320130401.do",
        )
        c1, c2 = st.columns(2)
        track_cond = c1.selectbox("当日馬場", options=["良", "稍重", "重", "不良"], index=0)
        weather = c2.selectbox("当日天候", options=["晴", "曇", "雨", "小雨", "雪"], index=0)

        with st.expander("予備：保存したHTMLファイルから読み込む（URL取得できない時）", expanded=False):
            uploaded_html = st.file_uploader(
                "出走馬詳細ページのHTMLファイル",
                type=["html", "htm"],
                key="mobile_html_upload",
            )

        run_btn = st.button(
            "🚀 勝率予測 ＋ 最新オッズを一括取得",
            type="primary",
            use_container_width=True,
        )

    if run_btn:
        step_label = "[1/4 出走表取得]"
        cleaned_input = race_url.strip()
        try:
            with st.spinner("出走表・最新オッズを取得し、AI勝率予測と解説を計算中..."):
                if uploaded_html is not None:
                    html_bytes = uploaded_html.getvalue()
                    resolved_url = cleaned_input
                else:
                    resolved_url, _ = normalize_nankan_uma_shosai_url(cleaned_input)
                    html_bytes = fetch_nankan_race_html(resolved_url)

                step_label = "[2/4 出走表HTML解析]"
                race_meta, runners_df, past_df = parse_nankan_race_html(html_bytes, source_url=resolved_url)

                step_label = "[3/4 特徴量生成]"
                live_feat = build_live_race_features(
                    race_meta=race_meta,
                    runners_df=runners_df,
                    past_df=past_df,
                    ref_stats=ref_stats,
                    track_condition=track_cond,
                    weather=weather,
                )

                step_label = "[4/4 AI勝率予測・SHAP計算]"
                shap_warn: str | None = None
                try:
                    pred_df, shap_details, _ = predict_race_with_explanations(
                        live_feat,
                        model_artifact=nk_artifact,
                        include_shap=True,
                        top_k_reasons=3,
                    )
                except Exception as exc_shap:
                    # クラウド環境で SHAP 計算のみ失敗した場合は勝率予測・買い目提案を止めずに続行
                    shap_warn = f"SHAP詳細解説をスキップしました（{type(exc_shap).__name__}: {exc_shap}）"
                    pred_df, shap_details, _ = predict_race_with_explanations(
                        live_feat,
                        model_artifact=nk_artifact,
                        include_shap=False,
                        top_k_reasons=3,
                    )

                multi_odds: dict[str, Any] | None = None
                odds_df = None
                odds_err = None
                try:
                    if race_meta.get("race_id"):
                        multi_odds = fetch_nankan_all_odds(str(race_meta["race_id"]))
                        odds_df = multi_odds.get("win_place")
                except Exception as exc_od:
                    odds_err = f"{type(exc_od).__name__}: {exc_od}"

                pred_df = _merge_odds_into_pred(pred_df, odds_df)
                pred_df["paddock_status"] = PADDOCK_STATUS_DEFAULT
                pred_df["paddock_note"] = ""

                st.session_state["mobile_race_state"] = {
                    "race_meta": race_meta,
                    "runners_df": runners_df,
                    "pred_df": pred_df,
                    "shap_details": shap_details,
                    "shap_warn": shap_warn,
                    "multi_odds": multi_odds,
                    "odds_err": odds_err,
                    "odds_version": 0,
                }
        except (NankanFetchError, Exception) as exc:
            st.error(f"取得・予測エラー {step_label}: ({type(exc).__name__}) {exc}")
            st.caption(f"入力値: `{cleaned_input}`")
            st.info(
                "※ この赤いエラー文をそのままコピーして教えていただければ、原因を即特定して修正できます。"
                "なお、クラウドサーバーからの接続が一時制限された場合は上の「予備：HTMLファイル読込」も使えます。"
            )
            return

    state = st.session_state.get("mobile_race_state")
    if state is None:
        st.info("南関東競馬の出走馬詳細URLを貼って「🚀 勝率予測 ＋ 最新オッズを一括取得」を押してください。")
        return

    race_meta = state["race_meta"]
    runners_df = state["runners_df"]
    base_pred: pd.DataFrame = state["pred_df"].copy()
    shap_details: dict[str, pd.DataFrame] = state["shap_details"]
    multi_odds = state.get("multi_odds")

    st.success(
        f"**{race_meta['race_date']} {race_meta['venue']} {race_meta['race_number']}R "
        f"{race_meta['race_name']}**（{race_meta['surface']}{race_meta['distance']}m / "
        f"{int(race_meta['num_runners'])}頭 / 発走 {race_meta['post_time']}）"
    )
    if race_meta.get("scratched_count", 0) > 0:
        scratched = runners_df[runners_df["is_scratched"]].apply(
            lambda r: f"{int(r['horse_number'])}番 {r['horse_name']}", axis=1
        ).tolist()
        st.warning(f"取消・除外馬を除外済み: {', '.join(scratched)}")
    if state.get("odds_err"):
        st.warning("最新オッズの自動取得に失敗しました。下の表に単勝オッズを手入力すれば買い目と期待値を即時計算できます。")

    tab_bet, tab_pred, tab_multi = st.tabs(
        ["💰 パドック＆買い目", "📊 予測順位・解説", "📈 全券種オッズEV"]
    )

    # =====================================================================
    # Tab 1: 当日パドック入力 & 勝負レース厚め買い目提案
    # =====================================================================
    with tab_bet:
        c_b1, c_b2 = st.columns(2)
        base_budget = int(
            c_b1.number_input("基本予算（1R・円）", min_value=500, max_value=100000, value=1000, step=500)
        )
        hot_mult = float(
            c_b2.number_input("勝負レース倍率", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
        )
        budget_mode = st.selectbox(
            "資金配分ルール",
            options=BUDGET_MODE_OPTIONS,
            index=0,
        )
        c_s1, c_s2 = st.columns([1.4, 1.0])
        style = c_s1.selectbox(
            "馬券スタイル",
            options=["複勝一点集中型", "本命堅実型", "バランス型", "期待値・穴狙い型"],
            index=0,
        )
        with c_s2:
            st.write("")
            if len(str(race_meta.get("race_id", ""))) == 16:
                if st.button("🔄 最新オッズ更新", use_container_width=True):
                    try:
                        with st.spinner("全券種オッズを再取得中..."):
                            fresh = fetch_nankan_all_odds(str(race_meta["race_id"]))
                            state["pred_df"] = _merge_odds_into_pred(state["pred_df"], fresh.get("win_place"))
                            state["multi_odds"] = fresh
                            state["odds_err"] = None
                            state["odds_version"] = int(state.get("odds_version", 0)) + 1
                            st.session_state["mobile_race_state"] = state
                        st.rerun()
                    except Exception as exc:
                        st.error(f"オッズ更新エラー: {exc}")

        st.markdown("#### ① パドック評価・オッズ確認（1タップで減点／除外）")
        st.caption("元気なし・暴れ馬は `× 明確なマイナス`（大幅減点）または `🚫 消し`（買い目から完全除外）を選択してください。")

        edit_src = base_pred[
            [
                "predicted_rank", "horse_number", "horse_name", "predicted_win_prob",
                "paddock_status", "paddock_note", "win_odds", "place_odds_low",
            ]
        ].copy()
        edit_src["prob_pct"] = (edit_src["predicted_win_prob"] * 100.0).round(1)
        edited = st.data_editor(
            edit_src[
                [
                    "horse_number", "horse_name", "prob_pct",
                    "paddock_status", "win_odds", "place_odds_low", "paddock_note",
                ]
            ],
            column_config={
                "horse_number": st.column_config.NumberColumn("番", disabled=True, format="%d", width="small"),
                "horse_name": st.column_config.TextColumn("馬名", disabled=True),
                "prob_pct": st.column_config.NumberColumn("勝率%", disabled=True, format="%.1f%%", width="small"),
                "paddock_status": st.column_config.SelectboxColumn(
                    "パドック評価",
                    options=PADDOCK_STATUS_OPTIONS,
                    required=True,
                ),
                "win_odds": st.column_config.NumberColumn("単勝", min_value=1.0, max_value=999.9, step=0.1, format="%.1f", width="small"),
                "place_odds_low": st.column_config.NumberColumn("複勝", min_value=1.0, max_value=999.9, step=0.1, format="%.1f", width="small"),
                "paddock_note": st.column_config.TextColumn("メモ"),
            },
            hide_index=True,
            use_container_width=True,
            key=f"mob_editor_{race_meta['race_id']}_{state.get('odds_version', 0)}",
        )

        work_df = base_pred.copy()
        work_df["paddock_status"] = edited["paddock_status"].fillna(PADDOCK_STATUS_DEFAULT).astype(str).to_numpy()
        work_df["paddock_note"] = edited["paddock_note"].fillna("").astype(str).to_numpy()
        work_df["win_odds"] = pd.to_numeric(edited["win_odds"], errors="coerce").to_numpy()
        work_df["place_odds_low"] = pd.to_numeric(edited["place_odds_low"], errors="coerce").to_numpy()
        state["pred_df"]["paddock_status"] = work_df["paddock_status"].to_numpy()
        state["pred_df"]["paddock_note"] = work_df["paddock_note"].to_numpy()

        value_df = analyze_odds_and_value(work_df)
        quality = assess_race_betting_quality(value_df)
        eff_budget, mult, budget_reason = compute_grade_adjusted_budget(
            base_budget_yen=base_budget,
            race_grade=quality["race_grade"],
            budget_mode=budget_mode,
            hot_multiplier=hot_mult,
        )
        rec = generate_betting_recommendations(
            value_df,
            budget_yen=eff_budget,
            style=style,
            multi_odds=multi_odds,
        )

        race_grade = rec["race_grade"]
        st.markdown(f"#### ② 推奨買い目（{style} / 今回投資 ¥{rec['total_stake_yen']:,}）")
        if rec["should_skip"] or eff_budget == 0:
            st.error(f"**{race_grade}** — {budget_reason}")
        elif race_grade.startswith("🔥") or race_grade.startswith("⭐"):
            st.success(f"**{race_grade}** — {budget_reason}")
        else:
            st.info(f"**{race_grade}** — {budget_reason}")

        with st.container(border=True):
            st.markdown(rec["advice_text"])
        if rec.get("pass_warning"):
            st.warning(rec["pass_warning"])

        tdf: pd.DataFrame = rec["tickets_df"]
        if not tdf.empty:
            k1, k2, k3 = st.columns(3)
            k1.metric("判定", race_grade.split("（")[0])
            k2.metric("点数", f"{len(tdf)} 点")
            k3.metric("推奨金額", f"¥{rec['total_stake_yen']:,}", delta=f"{mult:.1f}倍", delta_color="off")
            st.dataframe(
                tdf[["券種", "買い目", "推定的中率", "実オッズ", "推奨金額(円)"]].style.format(
                    {"推定的中率": "{:.1%}", "推奨金額(円)": "¥{:,.0f}"},
                    na_rep="-",
                ),
                use_container_width=True,
                hide_index=True,
            )
            with st.expander("各買い目の選定理由を見る", expanded=False):
                for _, tr in tdf.iterrows():
                    st.markdown(f"- **{tr['券種']} {tr['買い目']}（¥{int(tr['推奨金額(円)']):,}）**：{tr['選定理由']}")
        else:
            st.info("🛑 見送り（投資 ¥0）。資金を次の 🔥 勝負レースへ温存しましょう。")
            ref_rec = generate_betting_recommendations(
                value_df, budget_yen=base_budget, style=style, multi_odds=multi_odds
            )
            if not ref_rec["tickets_df"].empty:
                with st.expander(f"（参考）基本予算 ¥{base_budget:,} で買う場合の買い目", expanded=False):
                    st.dataframe(
                        ref_rec["tickets_df"][["券種", "買い目", "推定的中率", "実オッズ", "推奨金額(円)"]].style.format(
                            {"推定的中率": "{:.1%}", "推奨金額(円)": "¥{:,.0f}"},
                            na_rep="-",
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

    # =====================================================================
    # Tab 2: 予測順位・わかりやすい馬別解説・SHAP
    # =====================================================================
    with tab_pred:
        r0 = base_pred.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("想定ペース", str(r0["expected_pace"]))
        m2.metric("予測1位", f"{int(r0['horse_number'])}番 {r0['horse_name']}")
        m3.metric("1位勝率", f"{r0['predicted_win_prob']*100:.1f}%")

        st.plotly_chart(plot_race_win_probabilities(base_pred), use_container_width=True)

        st.markdown("#### 💬 上位評価馬のわかりやすい解説")
        for _, row in base_pred.head(3).iterrows():
            rk = int(row["predicted_rank"])
            badge = "🥇 本命" if rk == 1 else ("🥈 対抗" if rk == 2 else "🥉 単穴")
            with st.container(border=True):
                st.markdown(
                    f"**{badge}：{int(row['horse_number'])}番 {row['horse_name']}**"
                    f"（勝率 {row['predicted_win_prob']*100:.1f}% / 騎手 {row['jockey_name']} / 脚質 {row['running_style']}）"
                )
                st.markdown(str(row.get("explanation_text", "")))

        if len(base_pred) > 3:
            with st.expander(f"4位以下の全出走馬の解説（残り {len(base_pred)-3} 頭）", expanded=False):
                for _, row in base_pred.iloc[3:].iterrows():
                    st.markdown(
                        f"**予測{int(row['predicted_rank'])}位：{int(row['horse_number'])}番 {row['horse_name']}**"
                        f"（勝率 {row['predicted_win_prob']*100:.1f}%）"
                    )
                    st.markdown(str(row.get("explanation_text", "")))
                    st.divider()

        st.markdown("#### 🔍 個別馬のSHAP根拠")
        ordered_keys = [f"{int(r['horse_number'])}番 {r['horse_name']}" for _, r in base_pred.iterrows()]
        sel_horse = st.selectbox("確認する馬を選択", options=ordered_keys)
        if sel_horse in shap_details:
            st.plotly_chart(
                plot_horse_shap_contributions(shap_details[sel_horse], sel_horse, top_n=10),
                use_container_width=True,
            )

    # =====================================================================
    # Tab 3: オッズ vs 勝率マップ & 全券種（馬連・ワイド・馬単・3連複）EV表
    # =====================================================================
    with tab_multi:
        st.plotly_chart(plot_odds_vs_probability(value_df), use_container_width=True)

        multi_ev: dict[str, pd.DataFrame] = rec.get("multi_ev_tables") or {}
        if any(not tbl.empty for tbl in multi_ev.values()):
            st.markdown("#### 全券種 実オッズ＆期待値ランキング（パドック反映後）")
            mt1, mt2, mt3, mt4 = st.tabs(["馬連", "ワイド", "馬単", "3連複"])
            for tab_o, key_n in ((mt1, "馬連"), (mt2, "ワイド"), (mt3, "馬単"), (mt4, "3連複")):
                with tab_o:
                    tbl = multi_ev.get(key_n, pd.DataFrame())
                    if tbl.empty:
                        st.info(f"{key_n}の実オッズはまだ取得されていません。")
                    else:
                        fmt_map = {
                            "推定的中率": "{:.2%}",
                            "実オッズ": "{:.1f}倍",
                            "期待値(EV)": "{:.2f}",
                            "下限オッズ": "{:.1f}倍",
                            "期待値(EV・下限)": "{:.2f}",
                        }
                        act_fmt = {
                            k: v for k, v in fmt_map.items()
                            if k in tbl.columns and pd.api.types.is_numeric_dtype(tbl[k])
                        }
                        st.dataframe(tbl.style.format(act_fmt, na_rep="-"), use_container_width=True, hide_index=True)
        else:
            st.info("馬連・ワイド・馬単・3連複の実オッズが取得されると、ここに期待値ランキングが表示されます。")


if __name__ == "__main__":
    main()
