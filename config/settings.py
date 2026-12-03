"""競馬予測アプリケーション全体の設定・統一スキーマ定義."""

from __future__ import annotations

from pathlib import Path

# プロジェクトルートと各ディレクトリ
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATABASE_DIR = DATA_DIR / "database"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# SQLite データベースパス
DEFAULT_DB_PATH = DATABASE_DIR / "horse_racing.sqlite3"
METADATA_LOG_PATH = PROCESSED_DATA_DIR / "data_ingestion_metadata.json"

# 1行 = 「1頭の1レース」として管理する統一スキーマ（標準カラム名）
STANDARD_RACE_COLUMNS = [
    "race_id",          # レースID
    "race_date",        # 開催日 (YYYY-MM-DD)
    "venue",            # 競馬場 (例: 東京, 中山, 京都, 阪神...)
    "race_number",      # レース番号 (1-12)
    "race_name",        # レース名
    "surface",          # 芝・ダート (芝 / ダート / 障害)
    "distance",         # 距離 (m)
    "turn_direction",   # 回り方向 (右 / 左 / 直線)
    "track_condition",  # 馬場状態 (良 / 稍重 / 重 / 不良)
    "weather",          # 天候 (晴 / 曇 / 雨 / 小雨 / 雪 / 小雪)
    "num_runners",      # 出走頭数
]

STANDARD_HORSE_COLUMNS = [
    "horse_id",           # 馬ID
    "horse_name",         # 馬名
    "bracket_number",     # 枠番
    "horse_number",       # 馬番
    "sex",                # 性別 (牡 / 牝 / セ)
    "age",                # 年齢
    "jockey_id",          # 騎手ID (存在する場合)
    "jockey_name",        # 騎手
    "trainer_id",         # 調教師ID (存在する場合)
    "trainer_name",       # 調教師
    "weight_carried",     # 斤量 (kg)
    "horse_weight",       # 馬体重 (kg)
    "horse_weight_diff",  # 前走からの馬体重増減 (kg)
    "win_odds",           # 単勝オッズ (確定オッズは事前特徴量に使用禁止)
    "popularity",         # 単勝人気 (確定人気は事前特徴量に使用禁止)
]

STANDARD_RESULT_COLUMNS = [
    "finish_position",    # 着順 (目的変数・過去成績集計用。当該レースの特徴量に使用禁止)
    "finish_note",        # 着順注記 (中/取/除/降/失 等)
    "finish_time_sec",    # 走破タイム (秒)
    "margin_sec",         # 1着とのタイム差 (秒)
    "margin_text",        # 元の着差表記 (クビ, 1/2 等)
    "last_3f_sec",        # 上がり3ハロン (秒)
    "corner_positions",   # コーナー通過順位 (例: "3-3-2-1")
    "data_source",        # データ取得元識別子
]

STANDARD_ALL_COLUMNS = (
    STANDARD_RACE_COLUMNS
    + STANDARD_HORSE_COLUMNS
    + STANDARD_RESULT_COLUMNS
)

# JRA 10競馬場の回り方向（右回り / 左回り）
VENUE_TURN_DIRECTION = {
    "札幌": "右",
    "函館": "右",
    "福島": "右",
    "新潟": "左",
    "東京": "左",
    "中山": "右",
    "中京": "左",
    "京都": "右",
    "阪神": "右",
    "小倉": "右",
}

# サポート対象のデータソース種別（データソースごとに読み込み処理を分離）
SUPPORTED_DATA_SOURCES = {
    "kaggle_takamotoki": {
        "display_name": "Kaggle: JRA Horse Racing Dataset 1986-2021 (takamotoki)",
        "url": "https://www.kaggle.com/datasets/takamotoki/jra-horse-racing-dataset",
        "coverage": "1986-01-05 ～ 2021-07-31（JRA全10競馬場）",
        "license": "CC BY 4.0（個人研究・分析用途推奨、商用再配布は原典権利に注意）",
        "expected_subdir": "kaggle_takamotoki",
    },
    "kaggle_jra_2010_2025": {
        "display_name": "Kaggle: Japan Horse Racing Data 2010-2025 (JRA抽出)",
        "url": "https://www.kaggle.com/datasets (Japan Horse Racing Data 2010-2025)",
        "coverage": "2010年 ～ 2025年（注意: date列にYYYY-場コード-開催回が入る既知欠陥あり）",
        "license": "Kaggle掲載ライセンスに準拠（個人研究・分析用途）",
        "expected_subdir": "kaggle_jra_2010_2025",
    },
    "kaggle_merged_jra": {
        "display_name": "Kaggle統合 (1986-2021正確な開催日 + 2010-2025実馬ID/騎手ID付与)",
        "url": "kaggle_takamotoki + kaggle_jra_2010_2025 結合",
        "coverage": "1986-01-05 ～ 2021-07-31（2010年以降は実horse_id/jockey_id結合済み）",
        "license": "各取得元データセットの利用条件に準拠",
        "expected_subdir": "kaggle_takamotoki",
    },
    "standard_csv": {
        "display_name": "標準統一スキーマ CSV",
        "url": "ローカル配置",
        "coverage": "ユーザー提供ファイルに依存",
        "license": "データ取得元の利用規約に準拠",
        "expected_subdir": "standard",
    },
}

# JRA 10競馬場の名称セット
JRA_VENUES = frozenset(VENUE_TURN_DIRECTION.keys())

# 未来データリーク防止のため、当該レース予測の特徴量に含めてはならないカラム
LEAKAGE_FORBIDDEN_COLUMNS = {
    "finish_position",
    "finish_note",
    "finish_time_sec",
    "margin_sec",
    "margin_text",
    "last_3f_sec",
    "corner_positions",
    "win_odds",           # 確定後の単勝オッズは事前予測特徴量に使用しない
    "popularity",         # 確定人気順も同様に事前特徴量から除外
    "target_win",
}


def ensure_directories() -> None:
    """プロジェクトに必要なディレクトリを作成する."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        DATABASE_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
