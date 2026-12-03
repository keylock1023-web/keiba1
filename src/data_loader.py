"""過去レースデータの読み込み・正規化・統合・SQLite/CSV保存モジュール.

取得元の仕様差異を吸収するため、データソースごとにローダークラスを分離し、
1行 = 「1頭の1レース」の統一スキーマ（config.settings.STANDARD_ALL_COLUMNS）へ変換する。
データ取得元に存在しない項目は架空値で補完せず、欠損（NaN / None）として扱う。
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEFAULT_DB_PATH,
    JRA_VENUES,
    METADATA_LOG_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    STANDARD_ALL_COLUMNS,
    SUPPORTED_DATA_SOURCES,
    ensure_directories,
)

# 取消・除外扱いとする着順注記
SCRATCHED_NOTES = frozenset({"取", "除", "取消", "除外"})


class DataLoaderError(RuntimeError):
    """データ読み込み時の原因明示用例外."""


# ---------------------------------------------------------------------------
# 共通パース・正規化ヘルパー関数
# ---------------------------------------------------------------------------


def clean_string_series(series: pd.Series) -> pd.Series:
    """文字列列の前後空白を除去し、空文字や擬似欠損文字を NaN に正規化する."""
    if series.empty:
        return series.astype("object")
    mask_na = series.isna()
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.mask(mask_na | cleaned.isin(["", "nan", "None", "NaN", "NULL", "-"]), np.nan)
    return cleaned


def parse_time_to_seconds(series: pd.Series) -> pd.Series:
    """走破タイム（例: '1:34.3', '58.2'）を秒数（float）に変換する."""
    s = clean_string_series(series)
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    valid_mask = s.notna()
    if not valid_mask.any():
        return result

    valid_vals = s[valid_mask]
    # m:ss.d 形式
    has_colon = valid_vals.str.contains(":", regex=False)
    if has_colon.any():
        parts = valid_vals[has_colon].str.split(":", n=1, expand=True)
        mins = pd.to_numeric(parts[0], errors="coerce")
        secs = pd.to_numeric(parts[1], errors="coerce")
        result.loc[has_colon[has_colon].index] = mins * 60.0 + secs

    # ss.d 形式（コロンなし）
    no_colon = ~has_colon
    if no_colon.any():
        result.loc[no_colon[no_colon].index] = pd.to_numeric(valid_vals[no_colon], errors="coerce")

    # あり得ない値（0以下）は欠損化
    result = result.mask(result <= 0, np.nan)
    return result


def combine_corner_columns(df: pd.DataFrame, corner_cols: list[str]) -> pd.Series:
    """1〜4コーナーの数値列を '7-3-1' 形式の文字列へ結合する（全欠損は NaN）."""
    existing = [c for c in corner_cols if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index, dtype="object")

    formatted_cols: list[pd.Series] = []
    for col in existing:
        num = pd.to_numeric(df[col], errors="coerce")
        # 有効な正の整数のみ文字列化
        s = num.where(num > 0).map(lambda x: str(int(x)) if pd.notna(x) else "")
        formatted_cols.append(s)

    combined = formatted_cols[0]
    for s in formatted_cols[1:]:
        combined = np.where(
            (combined != "") & (s != ""),
            combined + "-" + s,
            np.where(combined != "", combined, s),
        )
    result = pd.Series(combined, index=df.index, dtype="object")
    return result.mask(result == "", np.nan)


def parse_sex_age(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'牡3', '牝4', 'セ5', 'せん5' 等から性別と年齢を抽出する."""
    s = clean_string_series(series)
    extracted = s.str.extract(r"^(牡|牝|セ|せん|騸)\s*(\d+)$")
    sex = extracted[0].replace({"せん": "セ", "騸": "セ"})
    age = pd.to_numeric(extracted[1], errors="coerce")
    return sex, age


def parse_horse_weight_text(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'436(-4)' や '468(0)' や '470(+6)' から馬体重と増減を抽出する."""
    s = clean_string_series(series)
    extracted = s.str.extract(r"^(\d+(?:\.\d+)?)\s*(?:\(\s*([+-]?\d+(?:\.\d+)?)\s*\))?$")
    weight = pd.to_numeric(extracted[0], errors="coerce")
    diff = pd.to_numeric(extracted[1], errors="coerce")
    weight = weight.mask(weight <= 0, np.nan)
    return weight, diff


def compute_margin_seconds(df: pd.DataFrame) -> pd.Series:
    """同一レース内の最速走破タイム（1着タイム）との差（秒）を算出する."""
    if "race_id" not in df.columns or "finish_time_sec" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    winner_time = df.groupby("race_id", sort=False)["finish_time_sec"].transform("min")
    margin = (df["finish_time_sec"] - winner_time).round(3)
    return margin.mask(df["finish_time_sec"].isna(), np.nan)


def compute_num_runners(df: pd.DataFrame) -> pd.Series:
    """取消・除外を除いた実出走頭数をレースごとに算出する."""
    if "race_id" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    if "finish_note" in df.columns:
        is_active = ~df["finish_note"].isin(SCRATCHED_NOTES)
    else:
        is_active = pd.Series(True, index=df.index)
    return is_active.groupby(df["race_id"], sort=False).transform("sum").astype("int64")


def read_csv_with_fallback(path: Path, **kwargs: Any) -> pd.DataFrame:
    """複数の文字コード候補で安全にCSVを読み込む."""
    if not path.exists():
        raise DataLoaderError(f"CSVファイルが見つかりません: {path}")
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except Exception as exc:
            raise DataLoaderError(f"CSV読み込みに失敗しました ({path.name}): {exc}") from exc
    raise DataLoaderError(
        f"対応文字コード (utf-8-sig, utf-8, cp932, shift_jis) で読み込めませんでした: {path} ({last_err})"
    )


def enforce_standard_schema(df: pd.DataFrame, data_source: str) -> pd.DataFrame:
    """データフレームを統一スキーマに揃え、型を標準化する（欠損は補完しない）."""
    out = df.copy()
    out["data_source"] = data_source
    for col in STANDARD_ALL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    out = out[STANDARD_ALL_COLUMNS].copy()

    # 文字列系
    str_cols = [
        "race_id",
        "race_date",
        "venue",
        "race_name",
        "surface",
        "turn_direction",
        "track_condition",
        "weather",
        "horse_id",
        "horse_name",
        "sex",
        "jockey_id",
        "jockey_name",
        "trainer_id",
        "trainer_name",
        "finish_note",
        "margin_text",
        "corner_positions",
        "data_source",
    ]
    for col in str_cols:
        out[col] = clean_string_series(out[col])

    # 数値系
    num_cols = [
        "race_number",
        "distance",
        "num_runners",
        "bracket_number",
        "horse_number",
        "age",
        "weight_carried",
        "horse_weight",
        "horse_weight_diff",
        "win_odds",
        "popularity",
        "finish_position",
        "finish_time_sec",
        "margin_sec",
        "last_3f_sec",
    ]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


# ---------------------------------------------------------------------------
# データソース別ローダークラス
# ---------------------------------------------------------------------------


class BaseRaceDataLoader(ABC):
    """データソース別ローダーの抽象基底クラス."""

    source_id: str = ""
    source_name: str = ""

    def __init__(self, raw_dir: Path | None = None) -> None:
        self.raw_dir = raw_dir
        self.warnings: list[str] = []
        self.source_files: list[str] = []

    @abstractmethod
    def load(
        self,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        """統一スキーマのDataFrameを返す."""


class KaggleTakamotokiLoader(BaseRaceDataLoader):
    """Kaggle `takamotoki/jra-horse-racing-dataset` (1986-2021) 専用ローダー."""

    source_id = "kaggle_takamotoki"
    source_name = SUPPORTED_DATA_SOURCES["kaggle_takamotoki"]["display_name"]

    USECOLS = [
        "レースID",
        "レース日付",
        "競馬場名",
        "レース番号",
        "レース名",
        "障害区分",
        "芝・ダート区分",
        "右左回り・直線区分",
        "距離(m)",
        "天候",
        "馬場状態1",
        "着順",
        "着順注記",
        "枠番",
        "馬番",
        "馬名",
        "性別",
        "馬齢",
        "斤量",
        "騎手",
        "タイム",
        "着差",
        "1コーナー",
        "2コーナー",
        "3コーナー",
        "4コーナー",
        "上り",
        "単勝",
        "人気",
        "馬体重",
        "場体重増減",
        "調教師",
    ]

    def __init__(self, raw_dir: Path | None = None) -> None:
        super().__init__(raw_dir or (RAW_DATA_DIR / "kaggle_takamotoki"))

    def _find_result_csv(self) -> Path:
        assert self.raw_dir is not None
        candidates = sorted(self.raw_dir.glob("*race_result*.csv"))
        if not candidates:
            raise DataLoaderError(
                f"Kaggle (takamotoki) のレース結果CSV (*race_result*.csv) が見つかりません: {self.raw_dir}"
            )
        return candidates[0]

    def load(
        self,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        self.warnings = []
        csv_path = self._find_result_csv()
        self.source_files = [str(csv_path)]

        # 存在する列のみ読み込み
        header_cols = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns.tolist()
        usecols = [c for c in self.USECOLS if c in header_cols]
        raw = read_csv_with_fallback(csv_path, usecols=usecols, low_memory=False)

        # 年フィルタ（レース日付が YYYY-MM-DD 形式）
        race_date = clean_string_series(raw["レース日付"])
        if start_year is not None or end_year is not None:
            years = pd.to_numeric(race_date.str.slice(0, 4), errors="coerce")
            mask = pd.Series(True, index=raw.index)
            if start_year is not None:
                mask &= years >= start_year
            if end_year is not None:
                mask &= years <= end_year
            raw = raw.loc[mask].copy()
            race_date = race_date.loc[mask]

        if raw.empty:
            raise DataLoaderError(
                f"指定期間 ({start_year}〜{end_year}) に該当するレコードが存在しません: {csv_path.name}"
            )

        # 障害区分が '障害' の場合は surface を '障害' として明確に区別
        surface = clean_string_series(raw["芝・ダート区分"])
        if "障害区分" in raw.columns:
            obs_mask = clean_string_series(raw["障害区分"]) == "障害"
            surface = surface.mask(obs_mask, "障害")

        # 性別正規化
        sex = clean_string_series(raw["性別"]).replace({"せん": "セ", "騸": "セ"})

        # コーナー通過順位の結合
        corner_positions = combine_corner_columns(raw, ["1コーナー", "2コーナー", "3コーナー", "4コーナー"])

        # 走破タイム（秒）
        finish_time_sec = parse_time_to_seconds(raw["タイム"])

        # 着順注記と着順の整理（取消・除外・中止等で着順が数値でない場合は NaN）
        finish_note = clean_string_series(raw["着順注記"]) if "着順注記" in raw.columns else np.nan
        finish_position = pd.to_numeric(raw["着順"], errors="coerce")

        # 増減列名の既知タイポ（場体重増減 / 馬体重増減）両対応
        weight_diff_col = "場体重増減" if "場体重増減" in raw.columns else "馬体重増減"
        horse_weight_diff = raw[weight_diff_col] if weight_diff_col in raw.columns else np.nan

        df = pd.DataFrame(
            {
                "race_id": raw["レースID"].astype(str),
                "race_date": race_date,
                "venue": raw["競馬場名"],
                "race_number": raw["レース番号"],
                "race_name": raw["レース名"],
                "surface": surface,
                "distance": raw["距離(m)"],
                "turn_direction": raw["右左回り・直線区分"] if "右左回り・直線区分" in raw.columns else np.nan,
                "track_condition": raw["馬場状態1"],
                "weather": raw["天候"],
                "horse_id": np.nan,      # この単独データソースには未収録（欠損のまま保持）
                "horse_name": raw["馬名"],
                "bracket_number": raw["枠番"],
                "horse_number": raw["馬番"],
                "sex": sex,
                "age": raw["馬齢"],
                "jockey_id": np.nan,     # この単独データソースには未収録
                "jockey_name": raw["騎手"],
                "trainer_id": np.nan,    # この単独データソースには未収録
                "trainer_name": raw["調教師"],
                "weight_carried": raw["斤量"],
                "horse_weight": raw["馬体重"],
                "horse_weight_diff": horse_weight_diff,
                "win_odds": raw["単勝"],
                "popularity": raw["人気"] if "人気" in raw.columns else np.nan,
                "finish_position": finish_position,
                "finish_note": finish_note,
                "finish_time_sec": finish_time_sec,
                "margin_text": raw["着差"] if "着差" in raw.columns else np.nan,
                "last_3f_sec": raw["上り"],
                "corner_positions": corner_positions,
            }
        )

        # JRA 10競馬場に限定
        df["venue"] = clean_string_series(df["venue"])
        df = df[df["venue"].isin(JRA_VENUES)].copy()

        df["num_runners"] = compute_num_runners(df)
        df["margin_sec"] = compute_margin_seconds(df)

        self.warnings.append(
            "kaggle_takamotoki 単独データには horse_id / jockey_id / trainer_id が含まれないため欠損(NaN)として保持しています。"
        )
        return enforce_standard_schema(df, self.source_id)


class KaggleJra2010To2025Loader(BaseRaceDataLoader):
    """Kaggle `Japan Horse Racing Data 2010-2025` (keiba_races + keiba_results) 専用ローダー.

    注意:
        `keiba_races.csv` の `date` 列には、実データ確認の結果 `YYYY-場コード-開催回`
        が入る既知の欠陥がある。本ローダーは該当行を自動検知し、誤った日付を
        そのまま開催日として使わず NaN（欠損）として扱う。
    """

    source_id = "kaggle_jra_2010_2025"
    source_name = SUPPORTED_DATA_SOURCES["kaggle_jra_2010_2025"]["display_name"]

    SURFACE_MAP = {
        "芝": "芝",
        "ダ": "ダート",
        "ダート": "ダート",
        "障": "障害",
        "障害": "障害",
    }

    def __init__(self, raw_dir: Path | None = None) -> None:
        super().__init__(raw_dir or (RAW_DATA_DIR / "kaggle_jra_2010_2025"))

    def load_id_mapping(
        self,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        """(race_id, horse_number) -> (horse_id, jockey_id) の実ID対応表のみを高速に返す."""
        assert self.raw_dir is not None
        races_path = self.raw_dir / "keiba_races.csv"
        results_path = self.raw_dir / "keiba_results.csv"

        races = read_csv_with_fallback(races_path, usecols=["race_id", "venue"], low_memory=False)
        races["venue"] = clean_string_series(races["venue"])
        races = races[races["venue"].isin(JRA_VENUES)].copy()
        races["race_id"] = races["race_id"].astype(str).str.strip()

        if start_year is not None or end_year is not None:
            years = pd.to_numeric(races["race_id"].str.slice(0, 4), errors="coerce")
            mask = pd.Series(True, index=races.index)
            if start_year is not None:
                mask &= years >= start_year
            if end_year is not None:
                mask &= years <= end_year
            races = races.loc[mask]

        jra_race_ids = set(races["race_id"])
        results = read_csv_with_fallback(
            results_path,
            usecols=["race_id", "number", "horse_id", "jockey_id"],
            low_memory=False,
        )
        results["race_id"] = results["race_id"].astype(str).str.strip()
        results = results[results["race_id"].isin(jra_race_ids)].copy()
        results["horse_number"] = pd.to_numeric(results["number"], errors="coerce")
        results["horse_id"] = clean_string_series(results["horse_id"])
        results["jockey_id"] = clean_string_series(results["jockey_id"])

        mapping = (
            results[["race_id", "horse_number", "horse_id", "jockey_id"]]
            .dropna(subset=["race_id", "horse_number"])
            .drop_duplicates(subset=["race_id", "horse_number"], keep="first")
        )
        return mapping

    def load(
        self,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        assert self.raw_dir is not None
        self.warnings = []
        races_path = self.raw_dir / "keiba_races.csv"
        results_path = self.raw_dir / "keiba_results.csv"
        self.source_files = [str(races_path), str(results_path)]

        races = read_csv_with_fallback(races_path, low_memory=False)
        races["venue"] = clean_string_series(races["venue"])
        races = races[races["venue"].isin(JRA_VENUES)].copy()
        races["race_id"] = races["race_id"].astype(str).str.strip()

        if start_year is not None or end_year is not None:
            years = pd.to_numeric(races["race_id"].str.slice(0, 4), errors="coerce")
            mask = pd.Series(True, index=races.index)
            if start_year is not None:
                mask &= years >= start_year
            if end_year is not None:
                mask &= years <= end_year
            races = races.loc[mask].copy()

        # date列が YYYY-場コード-開催回 になっていないか厳密検査
        raw_date = clean_string_series(races["date"])
        fake_pattern = (
            races["race_id"].str.slice(0, 4)
            + "-"
            + races["race_id"].str.slice(4, 6)
            + "-"
            + races["race_id"].str.slice(6, 8)
        )
        is_corrupted_date = raw_date == fake_pattern
        corrupted_count = int(is_corrupted_date.sum())
        if corrupted_count > 0:
            self.warnings.append(
                f"keiba_races.csv の date 列 {corrupted_count}/{len(races)} 件が "
                "'YYYY-場コード-開催回' の誤日付と判明したため、誤用防止のため race_date を欠損(NaN)扱いとしました。"
            )
            races["race_date"] = raw_date.mask(is_corrupted_date, np.nan)
        else:
            races["race_date"] = raw_date

        jra_race_ids = set(races["race_id"])
        results = read_csv_with_fallback(results_path, low_memory=False)
        results["race_id"] = results["race_id"].astype(str).str.strip()
        results = results[results["race_id"].isin(jra_race_ids)].copy()

        merged = results.merge(races, on="race_id", how="inner")

        sex, age = parse_sex_age(merged["sex_age"])
        horse_weight, horse_weight_diff = parse_horse_weight_text(merged["horse_weight"])

        rank_clean = clean_string_series(merged["rank"])
        finish_position = pd.to_numeric(rank_clean, errors="coerce")
        finish_note = rank_clean.where(finish_position.isna(), np.nan)

        surface = clean_string_series(merged["course_type"]).map(self.SURFACE_MAP)

        df = pd.DataFrame(
            {
                "race_id": merged["race_id"],
                "race_date": merged["race_date"],
                "venue": merged["venue"],
                "race_number": merged["race_number"],
                "race_name": merged["race_name"],
                "surface": surface,
                "distance": merged["distance"],
                "turn_direction": merged["turn"],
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
        return enforce_standard_schema(df, self.source_id)


class KaggleMergedJraLoader(BaseRaceDataLoader):
    """正確な開催日 (kaggle_takamotoki) に実 horse_id / jockey_id (kaggle_jra_2010_2025) を結合する統合ローダー."""

    source_id = "kaggle_merged_jra"
    source_name = SUPPORTED_DATA_SOURCES["kaggle_merged_jra"]["display_name"]

    def __init__(
        self,
        takamotoki_dir: Path | None = None,
        jra_2010_2025_dir: Path | None = None,
    ) -> None:
        super().__init__(takamotoki_dir or (RAW_DATA_DIR / "kaggle_takamotoki"))
        self.takamotoki_loader = KaggleTakamotokiLoader(takamotoki_dir)
        self.jra_2010_2025_loader = KaggleJra2010To2025Loader(jra_2010_2025_dir)

    def load(
        self,
        start_year: int | None = 2010,
        end_year: int | None = 2021,
    ) -> pd.DataFrame:
        self.warnings = []
        base_df = self.takamotoki_loader.load(start_year=start_year, end_year=end_year)
        self.source_files = list(self.takamotoki_loader.source_files)

        # 2010年以降の実 horse_id / jockey_id マッピングを正規結合（存在しない場合は欠損のまま）
        races_path = self.jra_2010_2025_loader.raw_dir / "keiba_races.csv"  # type: ignore[operator]
        results_path = self.jra_2010_2025_loader.raw_dir / "keiba_results.csv"  # type: ignore[operator]

        if races_path.exists() and results_path.exists():
            id_map = self.jra_2010_2025_loader.load_id_mapping(
                start_year=max(2010, start_year) if start_year else 2010,
                end_year=end_year,
            )
            self.source_files.extend([str(races_path), str(results_path)])
            base_df = base_df.drop(columns=["horse_id", "jockey_id"]).merge(
                id_map,
                on=["race_id", "horse_number"],
                how="left",
            )
            matched = int(base_df["horse_id"].notna().sum())
            if matched < len(base_df):
                self.warnings.append(
                    f"全 {len(base_df):,} 行のうち {matched:,} 行に実 horse_id/jockey_id を結合しました。"
                    f"未一致の {len(base_df) - matched:,} 行は欠損(NaN)のまま保持しています。"
                )
        else:
            self.warnings.append(
                "kaggle_jra_2010_2025 が未配置のため、horse_id / jockey_id は欠損(NaN)のままです。"
            )

        self.warnings.append(
            "kaggle_jra_2010_2025 の 2021年8月〜2025年分は元CSVの date 列に開催日が存在しないため、時系列整合性確保のため統合対象外としています。"
        )
        return enforce_standard_schema(base_df, self.source_id)


class StandardCsvLoader(BaseRaceDataLoader):
    """統一スキーマCSVファイルを読み込む汎用ローダー."""

    source_id = "standard_csv"
    source_name = SUPPORTED_DATA_SOURCES["standard_csv"]["display_name"]

    def __init__(self, raw_dir: Path | None = None, file_path: Path | None = None) -> None:
        super().__init__(raw_dir or (RAW_DATA_DIR / "standard"))
        self.file_path = file_path

    def load(
        self,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        self.warnings = []
        if self.file_path is not None:
            files = [self.file_path]
        else:
            assert self.raw_dir is not None
            files = sorted(self.raw_dir.glob("*.csv"))
        if not files:
            raise DataLoaderError(f"標準CSVファイルが見つかりません: {self.file_path or self.raw_dir}")

        self.source_files = [str(p) for p in files]
        frames = [read_csv_with_fallback(p, low_memory=False) for p in files]
        df = pd.concat(frames, ignore_index=True)

        if "race_date" in df.columns and (start_year is not None or end_year is not None):
            years = pd.to_numeric(df["race_date"].astype(str).str.slice(0, 4), errors="coerce")
            mask = pd.Series(True, index=df.index)
            if start_year is not None:
                mask &= years >= start_year
            if end_year is not None:
                mask &= years <= end_year
            df = df.loc[mask].copy()

        return enforce_standard_schema(df, self.source_id)


def get_data_loader(source_id: str, **kwargs: Any) -> BaseRaceDataLoader:
    """データソースIDに対応するローダーインスタンスを返す."""
    registry: dict[str, type[BaseRaceDataLoader]] = {
        "kaggle_takamotoki": KaggleTakamotokiLoader,
        "kaggle_jra_2010_2025": KaggleJra2010To2025Loader,
        "kaggle_merged_jra": KaggleMergedJraLoader,
        "standard_csv": StandardCsvLoader,
    }
    if source_id not in registry:
        raise DataLoaderError(
            f"未対応のデータソースIDです: '{source_id}'。利用可能: {list(registry.keys())}"
        )
    return registry[source_id](**kwargs)


# ---------------------------------------------------------------------------
# メタデータ生成・SQLite/CSV永続化・読み込み関数
# ---------------------------------------------------------------------------


def build_ingestion_metadata(
    df: pd.DataFrame,
    source_id: str,
    source_files: list[str],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """データ取得元・取得日・収録期間・件数・各列欠損数を構造化辞書で返す."""
    valid_dates = df["race_date"].dropna()
    date_min = str(valid_dates.min()) if not valid_dates.empty else None
    date_max = str(valid_dates.max()) if not valid_dates.empty else None

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_rates = {
        col: round(float(df[col].isna().mean()), 6) if len(df) > 0 else 0.0
        for col in df.columns
    }

    unique_horses = (
        int(df["horse_id"].dropna().nunique())
        if df["horse_id"].notna().any()
        else int(df["horse_name"].dropna().nunique())
    )

    source_info = SUPPORTED_DATA_SOURCES.get(source_id, {})
    return {
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_id": source_id,
        "source_name": source_info.get("display_name", source_id),
        "source_url": source_info.get("url", "不明"),
        "source_license": source_info.get("license", "不明"),
        "source_files": source_files,
        "row_count": int(len(df)),
        "race_count": int(df["race_id"].dropna().nunique()),
        "horse_count": unique_horses,
        "horse_id_available_count": int(df["horse_id"].notna().sum()),
        "date_min": date_min,
        "date_max": date_max,
        "surface_counts": {
            str(k): int(v) for k, v in df["surface"].value_counts(dropna=False).items()
        },
        "missing_counts": missing_counts,
        "missing_rates": missing_rates,
        "warnings": warnings or [],
    }


def save_ingestion_metadata(
    metadata: dict[str, Any],
    path: Path = METADATA_LOG_PATH,
) -> Path:
    """メタデータをJSONファイルに保存する."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_ingestion_metadata(path: Path = METADATA_LOG_PATH) -> dict[str, Any] | None:
    """保存済みメタデータJSONを読み込む."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_to_csv(df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """統一スキーマのDataFrameをUTF-8 BOM付きCSVで保存する（Excel文字化け防止）."""
    ensure_directories()
    target = output_path or (PROCESSED_DATA_DIR / "jra_race_entries.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def save_to_sqlite(
    df: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
    table_name: str = "race_entries",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """統一スキーマのDataFrameとメタデータをSQLiteデータベースに保存する."""
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False, chunksize=20_000)
        cur = conn.cursor()
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_race_id ON {table_name} (race_id)")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_race_date ON {table_name} (race_date)")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_horse_id ON {table_name} (horse_id)")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_horse_name ON {table_name} (horse_name)")
        cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_jockey_name ON {table_name} (jockey_name)")

        if metadata is not None:
            meta_row = pd.DataFrame(
                [
                    {
                        "ingested_at_utc": metadata["ingested_at_utc"],
                        "source_id": metadata["source_id"],
                        "source_name": metadata["source_name"],
                        "row_count": metadata["row_count"],
                        "race_count": metadata["race_count"],
                        "horse_count": metadata["horse_count"],
                        "date_min": metadata["date_min"],
                        "date_max": metadata["date_max"],
                        "metadata_json": json.dumps(metadata, ensure_ascii=False),
                    }
                ]
            )
            meta_row.to_sql("ingestion_metadata", conn, if_exists="append", index=False)
        conn.commit()
    return db_path


def load_from_sqlite(
    db_path: Path = DEFAULT_DB_PATH,
    table_name: str = "race_entries",
    start_date: str | None = None,
    end_date: str | None = None,
    exclude_obstacles: bool = False,
) -> pd.DataFrame:
    """SQLiteデータベースから統一スキーマのレースデータを読み込む."""
    if not db_path.exists():
        raise DataLoaderError(
            f"SQLiteデータベースが存在しません: {db_path}。先にデータの読み込み・統合を実行してください。"
        )
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise DataLoaderError(f"不正なテーブル名です: {table_name}")

    clauses: list[str] = []
    params: list[Any] = []
    if start_date:
        clauses.append("race_date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("race_date <= ?")
        params.append(end_date)
    if exclude_obstacles:
        clauses.append("surface != '障害'")

    sql = f"SELECT * FROM {table_name}"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY race_date ASC, race_id ASC, horse_number ASC"

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def ingest_dataset(
    source_id: str = "kaggle_merged_jra",
    start_year: int | None = 2010,
    end_year: int | None = 2021,
    save_csv: bool = True,
    save_sqlite: bool = True,
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path | None = None,
    **loader_kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """指定データソースを読み込み、メタデータ記録・SQLite保存・CSV出力を一括実行する."""
    ensure_directories()
    loader = get_data_loader(source_id, **loader_kwargs)
    df = loader.load(start_year=start_year, end_year=end_year)
    # 時系列順に安定ソート
    df = df.sort_values(
        by=["race_date", "race_id", "horse_number"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    metadata = build_ingestion_metadata(
        df=df,
        source_id=loader.source_id,
        source_files=loader.source_files,
        warnings=loader.warnings,
    )
    save_ingestion_metadata(metadata)
    if save_sqlite:
        save_to_sqlite(df, db_path=db_path, metadata=metadata)
    if save_csv:
        save_to_csv(df, output_path=csv_path)
    return df, metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JRA過去レースデータの読み込み・統合スクリプト")
    parser.add_argument(
        "--source",
        default="kaggle_merged_jra",
        choices=list(SUPPORTED_DATA_SOURCES.keys()),
        help="読み込むデータソースID",
    )
    parser.add_argument("--start-year", type=int, default=2010, help="開始年 (例: 2010)")
    parser.add_argument("--end-year", type=int, default=2021, help="終了年 (例: 2021)")
    parser.add_argument("--no-csv", action="store_true", help="統合CSV出力をスキップ")
    parser.add_argument("--no-sqlite", action="store_true", help="SQLite保存をスキップ")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    df_out, meta = ingest_dataset(
        source_id=args.source,
        start_year=args.start_year,
        end_year=args.end_year,
        save_csv=not args.no_csv,
        save_sqlite=not args.no_sqlite,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
