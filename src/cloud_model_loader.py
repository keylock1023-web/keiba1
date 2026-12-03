"""OS・Python・NumPyバージョン非依存のポータブルモデル読込モジュール（Streamlit Community Cloud 用）.

pickle / joblib を使わず、LightGBM ネイティブのモデルテキスト（.lgb.txt.gz）と
純粋な JSON（.json / .json.gz）からモデル・統計ルックアップを復元するため、
Windows (Python 3.14) で学習したモデルを Streamlit Cloud (Linux / Python 3.11-3.12) 上で
バージョンエラーなく安全に読み込める。
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


class PortableLGBMBinaryModel:
    """lgb.Booster を LGBMClassifier 互換の predict_proba / booster_ インターフェースでラップする."""

    def __init__(self, booster: lgb.Booster) -> None:
        self.booster_ = booster

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.asarray(self.booster_.predict(X), dtype=np.float64)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(X), dtype=np.float64)


def _load_lgb_booster_gz(path: Path) -> lgb.Booster:
    model_str = gzip.decompress(path.read_bytes()).decode("utf-8")
    return lgb.Booster(model_str=model_str)


def _decode_tuple_table(entries: list[list[Any]]) -> dict[tuple[Any, ...], Any]:
    out: dict[tuple[Any, ...], Any] = {}
    for k_list, val in entries:
        key = tuple(k_list)
        out[key] = tuple(val) if isinstance(val, list) else val
    return out


def load_portable_nankan_model_and_stats(
    portable_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """ポータブル形式（.lgb.txt.gz + .json.gz）から南関モデルバンドルと統計ルックアップを読み込む."""
    win_path = portable_dir / "nankan_win.lgb.txt.gz"
    top3_path = portable_dir / "nankan_top3.lgb.txt.gz"
    meta_path = portable_dir / "nankan_model_meta.json"
    stats_path = portable_dir / "nankan_reference_stats.json.gz"

    if not (win_path.exists() and meta_path.exists() and stats_path.exists()):
        raise FileNotFoundError(f"ポータブルモデルファイルが不足しています: {portable_dir}")

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    win_model = PortableLGBMBinaryModel(_load_lgb_booster_gz(win_path))
    top3_model = PortableLGBMBinaryModel(_load_lgb_booster_gz(top3_path)) if top3_path.exists() else None

    artifact: dict[str, Any] = {
        "model": win_model,
        "top3_model": top3_model,
        "model_type": meta.get("model_type", "binary"),
        "norm_method": meta.get("norm_method", "proportional"),
        "best_iteration": meta.get("best_iteration", 0),
        "feature_cols": meta["feature_cols"],
        "categorical_cols": meta["categorical_cols"],
        "category_maps": meta["category_maps"],
        "split_summary": meta.get("split_summary", {}),
        "test_evaluation": meta.get("test_evaluation", {}),
        "trained_at_utc": meta.get("trained_at_utc", ""),
    }

    raw_stats: dict[str, Any] = json.loads(gzip.decompress(stats_path.read_bytes()).decode("utf-8"))
    ref_stats: dict[str, Any] = {
        "as_of_date": raw_stats.get("as_of_date", ""),
        "source_rows": raw_stats.get("source_rows", 0),
        "time_exact": _decode_tuple_table(raw_stats["time_exact"]),
        "time_fallback": _decode_tuple_table(raw_stats["time_fallback"]),
        "time_vd": _decode_tuple_table(raw_stats["time_vd"]),
        "jockey_all": raw_stats["jockey_all"],
        "jockey_venue": _decode_tuple_table(raw_stats["jockey_venue"]),
        "jockey_dist": _decode_tuple_table(raw_stats["jockey_dist"]),
        "trainer_all": raw_stats["trainer_all"],
        "jockey_prefix_map": raw_stats["jockey_prefix_map"],
        "trainer_prefix_map": raw_stats["trainer_prefix_map"],
    }
    return artifact, ref_stats
