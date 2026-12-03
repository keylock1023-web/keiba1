"""南関東4競馬場（nankankeiba.com）出走馬詳細ページの取得・HTMLパース・未知レース特徴量構築モジュール.

情報収集プロセス:
  - 方式1 (自動・単発): 入力URL (https://www.nankankeiba.com/uma_shosai/<race_id>.do) へ1回だけ HTTP GET
  - 方式2 (フォールバック): ブラウザで保存した HTML ファイルを直接読み込み
  ※ 1ページ内に全出走馬の基本情報＋過去5走＋通算/条件別成績が集約されているため、
     1頭ずつの個別アクセスや大量スクレイピングは一切行わない。
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import VENUE_TURN_DIRECTION
from src.data_loader import parse_time_to_seconds
from src.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    add_race_relative_features,
    assign_distance_bucket,
)
from src.nankan_model import NANKAN_VENUE_TURN
from src.race_pace import (
    PACE_STYLE_COMPATIBILITY_MAP,
    classify_running_style,
)

ALL_VENUE_TURN = {**VENUE_TURN_DIRECTION, **NANKAN_VENUE_TURN}

TRACK_COND_SHORT_MAP = {
    "良": "良",
    "稍": "稍重",
    "重": "重",
    "不": "不良",
}

VENUE_ABBR_MAP = {
    "大井": "大井", "大": "大井",
    "川崎": "川崎", "川": "川崎",
    "船橋": "船橋", "船": "船橋",
    "浦和": "浦和", "浦": "浦和",
    "東京": "東京", "中山": "中山", "京都": "京都", "阪神": "阪神",
    "中京": "中京", "新潟": "新潟", "福島": "福島", "小倉": "小倉",
    "札幌": "札幌", "函館": "函館",
    "門別": "門別", "盛岡": "盛岡", "水沢": "水沢", "金沢": "金沢",
    "笠松": "笠松", "名古屋": "名古屋", "名古": "名古屋",
    "園田": "園田", "姫路": "姫路", "高知": "高知", "佐賀": "佐賀",
}


class NankanFetchError(RuntimeError):
    """南関出馬表ページの取得・パース失敗時の原因明示例外."""


_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.nankankeiba.com/",
}

_NANKAN_VENUE_CODE_MAP: dict[str, str] = {
    "18": "浦和",
    "19": "船橋",
    "20": "大井",
    "21": "川崎",
}


def _http_get_nankan(url: str, timeout: int = 15, retries: int = 2) -> requests.Response:
    """南関公式ページへブラウザ互換ヘッダ付きで安全にHTTP GETする（一時通信エラー時のみ再試行）."""
    last_exc: Exception | None = None
    for attempt in range(max(retries, 1)):
        try:
            resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=timeout)
            if resp.status_code == 200 or attempt + 1 >= retries:
                return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5)
    assert last_exc is not None
    raise last_exc


def fetch_today_nankan_races(timeout: int = 15) -> list[dict[str, str]]:
    """南関公式トップから現在公開中のレース一覧（日付・競馬場・R・URL）を取得する."""
    try:
        resp = _http_get_nankan("https://www.nankankeiba.com/", timeout=timeout, retries=2)
    except Exception as exc:
        raise NankanFetchError(f"南関公式トップへの接続に失敗しました ({type(exc).__name__}): {exc}") from exc
    if resp.status_code != 200:
        raise NankanFetchError(f"南関公式トップから HTTP {resp.status_code} が返却されました。")

    text = _decode_nankan_html(resp.content)
    # トップページの開催中レースリンク (/analyze_top/, /uma_shosai/, /syutsuba/) から16桁IDを抽出
    ids = set(
        re.findall(
            r"/(?:analyze_top|uma_shosai|syutsuba)/(20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:18|19|20|21)\d{4}(?:0[1-9]|1[0-2]))\.do",
            text,
        )
    )
    # 新しい開催日を上に、同日内は 1R → 12R 昇順に並べる
    ordered_ids = sorted(ids, key=lambda r: (r[0:8], r[8:10], -int(r[14:16])), reverse=True)
    races: list[dict[str, str]] = []
    for rid in ordered_ids:
        yyyy, mm, dd = rid[0:4], rid[4:6], rid[6:8]
        vcode = rid[8:10]
        rno = int(rid[14:16])
        venue = _NANKAN_VENUE_CODE_MAP.get(vcode, vcode)
        races.append(
            {
                "race_id": rid,
                "label": f"{yyyy}-{mm}-{dd} {venue} {rno}R",
                "url": f"https://www.nankankeiba.com/uma_shosai/{rid}.do",
            }
        )
    return races


def normalize_nankan_uma_shosai_url(url_or_race_id: str) -> tuple[str, str]:
    """スマホ版URL (/sp/...)・出馬表 (/syutsuba/...)・オッズ (/odds/...)・16桁IDをPC版出走馬詳細URLへ自動変換する."""
    cleaned = url_or_race_id.strip()
    if not cleaned:
        raise NankanFetchError("URLまたは16桁のレースIDを入力してください。")

    # 16桁の南関レースID（先頭20xx、オッズの18桁末尾01/04等からも先頭16桁を抽出）
    m_id = re.search(r"(20\d{14})", cleaned)
    if m_id:
        race_id = m_id.group(1)
        if cleaned.isdigit() or "nankankeiba.com" in cleaned:
            return f"https://www.nankankeiba.com/uma_shosai/{race_id}.do", race_id

    # 14桁の開催日一覧URL (/program/20261203201304.do) を貼ってしまった場合の親切ガイド
    if "nankankeiba.com" in cleaned and re.search(r"/program/(20\d{12})\.do", cleaned):
        raise NankanFetchError(
            "入力されたURLは「開催日のレース一覧ページ（14桁）」です。"
            "1R〜12Rのいずれかのレースを開いたURL（16桁）を貼るか、上の「開催中レース一覧を取得」ボタンから選んでください。"
        )

    if not cleaned.startswith(("http://", "https://")):
        raise NankanFetchError("URLは http:// または https:// で始まる形式（または16桁のレースID）で入力してください。")
    if "nankankeiba.com" not in cleaned:
        raise NankanFetchError(
            "現在対応しているURLは南関東4競馬場公式（nankankeiba.com）のレースURLです（netkeiba等には未対応です）。"
        )
    raise NankanFetchError(
        f"URLから16桁の南関レースIDを特定できませんでした（入力: {cleaned}）。"
        "各レースの出馬表・出走馬詳細・オッズページのURLを貼り付けてください。"
    )


def fetch_nankan_race_html(url: str, timeout: int = 15) -> bytes:
    """指定された南関東競馬のURL（スマホ版・出馬表・オッズ等も自動変換）から出走馬詳細HTMLを取得する."""
    target_url, _ = normalize_nankan_uma_shosai_url(url)
    try:
        resp = _http_get_nankan(target_url, timeout=timeout, retries=2)
    except Exception as exc:
        raise NankanFetchError(
            f"URLへの接続に失敗しました（{type(exc).__name__}: {exc} / 対象: {target_url}）。"
            "クラウドサーバーからの接続が制限されている場合は、HTMLファイル読込をご利用ください。"
        ) from exc

    if resp.status_code != 200:
        raise NankanFetchError(
            f"HTTP {resp.status_code} が返却されました（対象URL: {target_url}）。"
            "URLが正しいか確認するか、HTMLファイルをアップロードしてご利用ください。"
        )
    return resp.content


def fetch_nankan_odds(race_id_or_url: str, timeout: int = 15) -> pd.DataFrame:
    """南関東4競馬場公式オッズページ (/odds/<race_id>01.do) から単勝・複勝オッズを単発取得する."""
    s = race_id_or_url.strip()
    m = re.search(r"(\d{16})", s)
    if not m:
        raise NankanFetchError(
            f"16桁の南関レースIDを特定できませんでした: '{race_id_or_url}'"
        )
    race_id = m.group(1)
    odds_url = f"https://www.nankankeiba.com/odds/{race_id}01.do"
    try:
        resp = requests.get(
            odds_url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
            },
            timeout=timeout,
        )
    except Exception as exc:
        raise NankanFetchError(f"オッズページへの接続に失敗しました: {exc}") from exc

    if resp.status_code != 200:
        raise NankanFetchError(f"オッズページから HTTP {resp.status_code} が返却されました: {odds_url}")

    return parse_nankan_odds_html(resp.content)


def parse_nankan_odds_html(html_bytes: bytes) -> pd.DataFrame:
    """南関単勝・複勝オッズページのHTMLバイト列から各馬オッズを抽出する.

    同枠2頭目以降は枠番セルが rowspan で省略されるため、
    len(cells) == 5 ([枠番, 馬番, 馬名, 単勝, 複勝]) と
    len(cells) == 4 ([馬番, 馬名, 単勝, 複勝]) の両方に対応する。
    """
    text = _decode_nankan_html(html_bytes)
    soup = BeautifulSoup(text, "html.parser")
    table = soup.find("table", class_="nk23_c-table04__table")
    if table is None:
        raise NankanFetchError("単勝・複勝オッズテーブルが見つかりませんでした（発売前の可能性があります）。")

    rows: list[dict[str, Any]] = []
    seen_nums: set[int] = set()
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if len(cells) not in (4, 5):
            continue
        # 後ろから数えると 4セル/5セルどちらでも [-4]=馬番, [-2]=単勝, [-1]=複勝 で一致する
        uma_txt = _clean_text(cells[-4].get_text())
        if not uma_txt.isdigit():
            continue
        h_num = int(uma_txt)
        if h_num in seen_nums:
            continue
        seen_nums.add(h_num)

        win_txt = _clean_text(cells[-2].get_text())
        place_txt = _clean_text(cells[-1].get_text())

        m_w = re.search(r"(\d+(?:\.\d+)?)", win_txt)
        win_odds = float(m_w.group(1)) if m_w else float("nan")

        p_nums = re.findall(r"\d+(?:\.\d+)?", place_txt)
        place_low = float(p_nums[0]) if len(p_nums) >= 1 else float("nan")
        place_high = float(p_nums[1]) if len(p_nums) >= 2 else place_low

        rows.append(
            {
                "horse_number": h_num,
                "win_odds": win_odds,
                "place_odds_low": place_low,
                "place_odds_high": place_high,
            }
        )

    if not rows:
        raise NankanFetchError("オッズ行を抽出できませんでした（発売前または構造変更の可能性があります）。")
    return pd.DataFrame(rows).sort_values("horse_number").reset_index(drop=True)


def _parse_odds_range_value(txt: str) -> tuple[float, float] | None:
    """'12.0' または '3.7 -4.6' から (low, high) の数値ペアを抽出する（'－' 等は None）."""
    nums = re.findall(r"\d+(?:\.\d+)?", _clean_text(txt))
    if not nums:
        return None
    low = float(nums[0])
    high = float(nums[1]) if len(nums) >= 2 else low
    return low, high


def _parse_nankan_matrix_odds_table(
    table: Tag,
    ordered: bool = False,
    is_range: bool = False,
) -> dict[tuple[int, ...], Any]:
    """南関公式の三角折り畳みマトリクスオッズ表 (table.nk23_c-table02__table) を汎用パースする.

    - colspan="2" の th が現れるたびに、その列グループの軸キー（例: '9' や '1-10'）を更新する。
    - 続く (th=相手馬番, td=オッズ) のペアから組み合わせキーとオッズ値を抽出する。
    """
    col_headers: dict[int, tuple[int, ...]] = {}
    results: dict[tuple[int, ...], Any] = {}

    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        col_pos = 0
        idx = 0
        while idx < len(cells):
            cell = cells[idx]
            colspan = int(cell.get("colspan") or 1)
            txt = _clean_text(cell.get_text(" ", strip=True))
            group_idx = col_pos // 2

            if cell.name == "th" and colspan >= 2:
                # 新しい軸ヘッダー（例: '1', '9', '1-10'）
                nums = [int(x) for x in re.findall(r"\d+", txt)]
                if nums:
                    col_headers[group_idx] = tuple(nums)
                else:
                    col_headers.pop(group_idx, None)
                col_pos += colspan
                idx += 1
                continue

            # データペア: th(相手馬番) + td(オッズ)
            if cell.name == "th" and idx + 1 < len(cells) and cells[idx + 1].name == "td":
                partner_txt = txt
                odds_txt = _clean_text(cells[idx + 1].get_text(" ", strip=True))
                base_key = col_headers.get(group_idx)
                if base_key and partner_txt.isdigit():
                    partner = int(partner_txt)
                    parsed = _parse_odds_range_value(odds_txt)
                    if parsed is not None and partner not in base_key:
                        raw_combo = base_key + (partner,)
                        combo = raw_combo if ordered else tuple(sorted(raw_combo))
                        results[combo] = parsed if is_range else parsed[0]
                col_pos += 2
                idx += 2
                continue

            col_pos += colspan
            idx += 1

    return results


def parse_nankan_quinella_wide_html(html_bytes: bytes) -> dict[str, Any]:
    """/odds/<race_id>04.do のHTMLから単勝・複勝・馬連（普通馬複）・ワイドを一括パースする."""
    text = _decode_nankan_html(html_bytes)
    soup = BeautifulSoup(text, "html.parser")

    win_place_df: pd.DataFrame | None = None
    try:
        win_place_df = parse_nankan_odds_html(html_bytes)
    except NankanFetchError:
        win_place_df = None

    matrix_tables = soup.find_all("table", class_="nk23_c-table02__table")
    quinella: dict[tuple[int, int], float] = {}
    wide: dict[tuple[int, int], tuple[float, float]] = {}

    for tb in matrix_tables:
        prev_h = tb.find_previous(["h2", "h3", "h4", "p", "div"], class_=re.compile(r"title|head", re.I))
        heading = _clean_text(prev_h.get_text(" ", strip=True)) if prev_h else ""
        if "ワイド" in heading:
            parsed = _parse_nankan_matrix_odds_table(tb, ordered=False, is_range=True)
            wide.update({(k[0], k[1]): v for k, v in parsed.items() if len(k) == 2})
        elif "馬複" in heading or not quinella:
            parsed = _parse_nankan_matrix_odds_table(tb, ordered=False, is_range=False)
            quinella.update({(k[0], k[1]): float(v) for k, v in parsed.items() if len(k) == 2})

    return {
        "win_place": win_place_df,
        "quinella": quinella,
        "wide": wide,
    }


def parse_nankan_exacta_html(html_bytes: bytes) -> dict[tuple[int, int], float]:
    """/odds/<race_id>03.do のHTMLから馬単全組み合わせオッズをパースする."""
    text = _decode_nankan_html(html_bytes)
    soup = BeautifulSoup(text, "html.parser")
    exacta: dict[tuple[int, int], float] = {}
    for tb in soup.find_all("table", class_="nk23_c-table02__table"):
        parsed = _parse_nankan_matrix_odds_table(tb, ordered=True, is_range=False)
        exacta.update({(k[0], k[1]): float(v) for k, v in parsed.items() if len(k) == 2})
    return exacta


def parse_nankan_trio_html(html_bytes: bytes) -> dict[tuple[int, int, int], float]:
    """/odds/<race_id>09.do のHTMLから三連複全組み合わせオッズをパースする."""
    text = _decode_nankan_html(html_bytes)
    soup = BeautifulSoup(text, "html.parser")
    trio: dict[tuple[int, int, int], float] = {}
    for tb in soup.find_all("table", class_="nk23_c-table02__table"):
        parsed = _parse_nankan_matrix_odds_table(tb, ordered=False, is_range=False)
        trio.update({(k[0], k[1], k[2]): float(v) for k, v in parsed.items() if len(k) == 3})
    return trio


def fetch_nankan_all_odds(
    race_id_or_url: str,
    include_exacta: bool = True,
    include_trio: bool = True,
    timeout: int = 15,
) -> dict[str, Any]:
    """南関東公式オッズページから単勝・複勝・馬連・ワイド・馬単・3連複の実オッズを一括取得する.

    04.do (1ページで単勝/複勝/馬連/ワイド) + 03.do (馬単) + 09.do (3連複) の
    最小限のリクエスト（最大3回、各0.25秒間隔）で全主要券種を取得する。
    """
    m = re.search(r"(\d{16})", race_id_or_url.strip())
    if not m:
        raise NankanFetchError(f"16桁の南関レースIDを特定できませんでした: '{race_id_or_url}'")
    race_id = m.group(1)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    def _get(code: str) -> bytes:
        url = f"https://www.nankankeiba.com/odds/{race_id}{code}.do"
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            raise NankanFetchError(f"HTTP {resp.status_code}: {url}")
        return resp.content

    warnings: list[str] = []
    fetched_types: list[str] = []

    # 1. 04.do で 単勝・複勝・馬連・ワイドを一括取得
    try:
        qw = parse_nankan_quinella_wide_html(_get("04"))
    except Exception as exc:
        raise NankanFetchError(f"オッズページ(04.do)の取得に失敗しました: {exc}") from exc

    win_place_df = qw["win_place"]
    quinella = qw["quinella"]
    wide = qw["wide"]

    if win_place_df is not None and not win_place_df.empty:
        fetched_types.extend(["単勝", "複勝"])
    if quinella:
        fetched_types.append("馬連")
    if wide:
        fetched_types.append("ワイド")

    # 2. 03.do で馬単を取得
    exacta: dict[tuple[int, int], float] = {}
    if include_exacta:
        time.sleep(0.25)
        try:
            exacta = parse_nankan_exacta_html(_get("03"))
            if exacta:
                fetched_types.append("馬単")
        except Exception as exc:
            warnings.append(f"馬単オッズ取得スキップ: {exc}")

    # 3. 09.do で三連複を取得
    trio: dict[tuple[int, int, int], float] = {}
    if include_trio:
        time.sleep(0.25)
        try:
            trio = parse_nankan_trio_html(_get("09"))
            if trio:
                fetched_types.append("3連複")
        except Exception as exc:
            warnings.append(f"3連複オッズ取得スキップ: {exc}")

    return {
        "race_id": race_id,
        "win_place": win_place_df,
        "quinella": quinella,
        "wide": wide,
        "exacta": exacta,
        "trio": trio,
        "fetched_types": fetched_types,
        "warnings": warnings,
    }


def _decode_nankan_html(html_bytes: bytes) -> str:
    """Shift_JIS (cp932) / UTF-8 を自動判別してデコードする."""
    markers = ("出走表", "馬名", "南関東", "オッズ", "馬複", "ワイド", "単勝", "枠番")
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            text = html_bytes.decode(enc)
            if any(m in text for m in markers):
                return text
        except UnicodeDecodeError:
            continue
    return html_bytes.decode("cp932", errors="replace")


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _parse_signed_number(text: str) -> float:
    t = _clean_text(text)
    t = t.translate(str.maketrans("０１２３４５６７８９＋－−ー．", "0123456789+---."))
    if t in {"", "-", "--", "計不"}:
        return float("nan")
    if "±" in t:
        return 0.0
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", t)
    return float(m.group(1)) if m else float("nan")


def _parse_four_num_line(p_tag: Tag | None) -> tuple[int, int, int, int] | None:
    """'0 1 1 8'（1着・2着・3着・着外）形式の行をタプルに変換する（'--' のみなら None）."""
    if p_tag is None:
        return None
    spans = [s.get_text(strip=True) for s in p_tag.find_all("span")]
    if len(spans) == 4 and all(s.isdigit() for s in spans):
        return int(spans[0]), int(spans[1]), int(spans[2]), int(spans[3])
    txt = _clean_text(p_tag.get_text(" ", strip=True))
    nums = re.findall(r"\d+", txt)
    if len(nums) == 4:
        return int(nums[0]), int(nums[1]), int(nums[2]), int(nums[3])
    return None


def _counts_to_stats(counts: tuple[int, int, int, int] | None) -> tuple[float, float, float]:
    """(1着, 2着, 3着, 着外) -> (runs, win_rate, top3_rate)."""
    if counts is None:
        return float("nan"), float("nan"), float("nan")
    c1, c2, c3, c4 = counts
    runs = c1 + c2 + c3 + c4
    if runs <= 0:
        return 0.0, float("nan"), float("nan")
    return float(runs), float(c1 / runs), float((c1 + c2 + c3) / runs)


def _parse_past_run_cell(td: Tag, run_order: int, horse_number: int, horse_id: str, horse_name: str) -> dict[str, Any] | None:
    """td.cs-z1 〜 td.cs-z5 の1走分セルを構造化辞書へ変換する（能試・空セルは None）."""
    full_txt = _clean_text(td.get_text(" ", strip=True))
    if not full_txt or full_txt in {"-", "--"}:
        return None
    # 能力試験・調教試験は実戦過去走から除外
    if any(k in full_txt for k in ("能試", "能力", "調試", "調教")):
        return None

    # 着順
    pos_span = td.find("span", class_="nk23_u-text19")
    finish_pos = float("nan")
    if pos_span:
        m_pos = re.search(r"(\d+)", pos_span.get_text(strip=True))
        if m_pos:
            finish_pos = float(m_pos.group(1))

    # 過去レースID & 過去日付（hidden input が最も正確）
    rc_inp = td.find("input", id=re.compile(r"^rc_\d+_\d+$"))
    rcd_inp = td.find("input", id=re.compile(r"^rcd_\d+_\d+$"))
    past_race_id = rc_inp.get("value", "").strip() if rc_inp else ""
    past_race_date = None
    if rcd_inp and re.fullmatch(r"\d{8}", str(rcd_inp.get("value", "")).strip()):
        v = str(rcd_inp.get("value")).strip()
        past_race_date = f"{v[:4]}-{v[4:6]}-{v[6:8]}"

    # ヘッダ行 (例: 大井26.11.18 / 不外ダ 1200)
    header_p = td.find("p", class_="nk23_u-d-flex")
    past_venue = None
    past_track_cond = None
    past_surface = None
    past_distance = float("nan")

    if header_p:
        spans = header_p.find_all("span", class_="nk23_u-text10")
        for sp in spans:
            st = _clean_text(sp.get_text(" ", strip=True))
            # 競馬場 + 日付 (例: 大井26.11.18, 笠松26.11.2, 東京25.10.5)
            m_vd = re.match(r"^([^\d]+?)(\d{2})\.(\d{1,2})\.(\d{1,2})$", st)
            if m_vd:
                raw_v = m_vd.group(1).strip()
                past_venue = VENUE_ABBR_MAP.get(raw_v, raw_v)
                if past_race_date is None:
                    yy, mm, dd = int(m_vd.group(2)), int(m_vd.group(3)), int(m_vd.group(4))
                    yyyy = 2000 + yy if yy < 80 else 1900 + yy
                    past_race_date = f"{yyyy:04d}-{mm:02d}-{dd:02d}"
                continue
            # 馬場・コース・距離 (例: 不外ダ 1200, 良内ダ 1600, 良ダ 1400, 良芝 1600)
            m_cond = re.search(r"([良稍重不])?(?:内|外)?([ダ芝])\s*(\d{3,4})", st)
            if m_cond:
                if m_cond.group(1):
                    past_track_cond = TRACK_COND_SHORT_MAP.get(m_cond.group(1))
                past_surface = "ダート" if m_cond.group(2) == "ダ" else "芝"
                past_distance = float(m_cond.group(3))

    # レース名
    race_link = td.find("a", class_="race_name_len")
    past_race_name = _clean_text(race_link.get("title") or race_link.get_text()) if race_link else ""

    # 頭数・馬番・人気
    pop_span = td.find("span", class_="popularity")
    past_num_runners = float("nan")
    if pop_span:
        m_n = re.search(r"(\d+)頭", pop_span.get_text())
        if m_n:
            past_num_runners = float(m_n.group(1))

    # 騎手・斤量
    past_jockey = None
    past_weight_carried = float("nan")
    if pop_span and pop_span.find_next_sibling("span"):
        jk_txt = _clean_text(pop_span.find_next_sibling("span").get_text(" ", strip=True))
        m_jk = re.search(r"([^\d\s△▲☆◇★]+)\s*(\d+(?:\.\d+)?)", jk_txt)
        if m_jk:
            past_jockey = m_jk.group(1).strip()
            past_weight_carried = float(m_jk.group(2))

    # 馬体重
    wt_span = td.find("span", class_="weight")
    past_horse_weight = float("nan")
    if wt_span:
        m_wt = re.search(r"(\d{3,4})\s*kg", wt_span.get_text())
        if m_wt:
            past_horse_weight = float(m_wt.group(1))

    # タイム & 着差
    rt_span = td.find("span", class_="racetime")
    past_time_sec = float("nan")
    past_margin_sec = float("nan")
    if rt_span:
        rt_txt = _clean_text(rt_span.get_text(" ", strip=True))
        m_t = re.search(r"(\d+:\d+\.\d+|\d+\.\d+)", rt_txt)
        if m_t:
            past_time_sec = float(parse_time_to_seconds(pd.Series([m_t.group(1)])).iloc[0])
        m_mg = re.search(r"\(([+-]?\d+(?:\.\d+)?)\)", rt_txt)
        if pd.notna(finish_pos) and finish_pos == 1.0:
            past_margin_sec = 0.0
        elif m_mg:
            past_margin_sec = abs(float(m_mg.group(1)))

    # 上がり3F & 上がり順位
    f3_span = td.find("span", class_="furlongtime")
    past_last3f = float("nan")
    past_last3f_rank = float("nan")
    if f3_span:
        f3_txt = _clean_text(f3_span.get_text(" ", strip=True))
        m_3f = re.search(r"3F\s*(\d+\.\d+)", f3_txt)
        if m_3f:
            past_last3f = float(m_3f.group(1))
        m_rk = re.search(r"\((\d+)\)", f3_txt)
        if m_rk:
            past_last3f_rank = float(m_rk.group(1))

    # コーナー通過順位
    pos_p = td.find("p", class_="position")
    corners: list[str] = []
    if pos_p:
        for sp in pos_p.find_all("span"):
            v = sp.get_text(strip=True)
            if v.isdigit():
                corners.append(v)
    past_corners = "-".join(corners) if corners else None

    return {
        "horse_number": horse_number,
        "horse_id": horse_id,
        "horse_name": horse_name,
        "run_order": run_order,  # 1=前走, 2=前々走, ..., 5=5走前
        "past_race_id": past_race_id,
        "past_race_date": past_race_date,
        "past_venue": past_venue,
        "past_race_name": past_race_name,
        "past_surface": past_surface,
        "past_distance": past_distance,
        "past_track_condition": past_track_cond,
        "past_num_runners": past_num_runners,
        "past_finish_position": finish_pos,
        "past_finish_time_sec": past_time_sec,
        "past_margin_sec": past_margin_sec,
        "past_last_3f_sec": past_last3f,
        "past_last3f_rank": past_last3f_rank,
        "past_corner_positions": past_corners,
        "past_jockey_name": past_jockey,
        "past_weight_carried": past_weight_carried,
        "past_horse_weight": past_horse_weight,
    }


def parse_nankan_race_html(
    html_bytes: bytes,
    source_url: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """南関東競馬の出走馬詳細HTMLを解析し、(レース情報, 出走馬一覧, 過去5走一覧) を返す."""
    text = _decode_nankan_html(html_bytes)
    soup = BeautifulSoup(text, "html.parser")

    # 1. レース基本情報
    sub_el = soup.find("p", class_="nk23_c-tab1__subtitle")
    title_el = soup.find("h3", class_="nk23_c-tab1__title")
    subtitle = _clean_text(sub_el.get_text(" ", strip=True)) if sub_el else ""
    race_name = _clean_text(title_el.get_text(" ", strip=True)) if title_el else ""
    race_name = re.sub(r"\s*詳細\s*$", "", race_name).strip()

    if not subtitle:
        raise NankanFetchError(
            "南関東競馬の出走表情報（nk23_c-tab1__subtitle）が見つかりませんでした。"
            "出走馬詳細ページ（uma_shosai/...do）のHTMLであることを確認してください。"
        )

    m_rn = re.search(r"(\d+)R", subtitle)
    m_dt = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", subtitle)
    m_vn = re.search(r"(大井|川崎|船橋|浦和)", subtitle)
    m_dist = re.search(r"([ダ芝])\s*([\d,]+)\s*m", subtitle)
    m_io = re.search(r"（(内|外)）", subtitle)
    m_pt = re.search(r"発走時刻\s*(\d{1,2}:\d{2})", subtitle)

    race_number = int(m_rn.group(1)) if m_rn else 1
    race_date = (
        f"{int(m_dt.group(1)):04d}-{int(m_dt.group(2)):02d}-{int(m_dt.group(3)):02d}"
        if m_dt
        else ""
    )
    venue = m_vn.group(1) if m_vn else "大井"
    surface = "ダート" if (m_dist and m_dist.group(1) == "ダ") else "芝"
    distance = int(m_dist.group(2).replace(",", "")) if m_dist else 1600
    turn_direction = NANKAN_VENUE_TURN.get(venue, "右")
    post_time = m_pt.group(1) if m_pt else ""

    race_id = ""
    if source_url:
        m_id = re.search(r"(20\d{14})", source_url)
        if m_id:
            race_id = m_id.group(1)
    if not race_id:
        race_id = f"{race_date.replace('-', '')}_{venue}_{race_number:02d}"

    # 2. 出走馬詳細テーブル (table.tb-shousai)
    table = soup.find("table", class_="tb-shousai")
    if table is None:
        raise NankanFetchError("出走馬詳細テーブル（table.tb-shousai）が見つかりませんでした。")

    runner_rows: list[dict[str, Any]] = []
    past_rows: list[dict[str, Any]] = []

    current_bracket = 1
    seq_number = 0
    for tr in table.find_all("tr"):
        name_td = tr.find("td", class_="pr-umaName-textRound")
        uma_td = tr.find("td", class_="umaban")
        if name_td is None or uma_td is None:
            continue
        seq_number += 1

        # 枠番（同枠2頭目は rowspan で td.waku が省略されるため直前の枠番を継承）
        waku_td = tr.find("td", class_="waku")
        if waku_td is not None:
            w_txt = _clean_text(waku_td.get_text())
            if w_txt.isdigit():
                current_bracket = int(w_txt)

        # 馬番・取消判定
        uma_txt = _clean_text(uma_td.get_text())
        is_scratched = any(k in uma_txt for k in ("取消", "除外", "取", "除"))
        horse_number = int(uma_txt) if uma_txt.isdigit() else seq_number

        # 馬ID・馬名・性齢
        uma_link = name_td.find("a", href=re.compile(r"/uma_info/"))
        horse_id = ""
        horse_name = ""
        if uma_link:
            m_hid = re.search(r"/uma_info/(\w+)\.do", str(uma_link.get("href", "")))
            if m_hid:
                horse_id = m_hid.group(1)
            horse_name = _clean_text(uma_link.get_text())

        sex = None
        age = float("nan")
        m_sa = re.search(r"(牡|牝|セ|せん|騸)\s*(\d+)", _clean_text(name_td.get_text(" ", strip=True)))
        if m_sa:
            sex = "セ" if m_sa.group(1) in {"せん", "騸"} else m_sa.group(1)
            age = float(m_sa.group(2))

        # 騎手・斤量・調教師
        g1_td = tr.find("td", class_="cs-g1")
        jockey_short = ""
        trainer_short = ""
        weight_carried = float("nan")
        if g1_td:
            jk_a = g1_td.find("a", href=re.compile(r"/kis_info/"))
            tr_a = g1_td.find("a", href=re.compile(r"/cho_info/"))
            wt_sp = g1_td.find("span", class_="nk23_u-text12")
            if jk_a:
                jockey_short = _clean_text(jk_a.get_text())
            if tr_a:
                trainer_short = _clean_text(tr_a.get_text())
            if wt_sp:
                m_wc = re.search(r"(\d+(?:\.\d+)?)", wt_sp.get_text())
                if m_wc:
                    weight_carried = float(m_wc.group(1))

        # 当日馬体重・増減
        g2_td = tr.find("td", class_="cs-g2")
        horse_weight = float("nan")
        horse_weight_diff = float("nan")
        if g2_td:
            parts = [p.strip() for p in g2_td.stripped_strings]
            if len(parts) >= 1:
                horse_weight = _parse_signed_number(parts[0])
            if len(parts) >= 2:
                horse_weight_diff = _parse_signed_number(parts[1])

        # 参考オッズ（特徴量には絶対に使用しない）
        odds_td = tr.find("td", class_="cs-odds")
        win_odds = float("nan")
        if odds_td:
            m_od = re.search(r"(\d+\.\d+)", _clean_text(odds_td.get_text()))
            if m_od:
                win_odds = float(m_od.group(1))

        # ページ内公式集計セル（競馬場別・全成績、馬場別成績、今回騎手コンビ成績）
        # cs-ord2 の 5行: 浦和, 船橋, 大井, 川崎, 全成績
        venue_idx_map = {"浦和": 0, "船橋": 1, "大井": 2, "川崎": 3}
        ord2_td = tr.find("td", class_="cs-ord2")
        career_counts = None
        venue_counts = None
        if ord2_td:
            ps = ord2_td.find_all("p")
            if len(ps) >= 5:
                v_idx = venue_idx_map.get(venue)
                if v_idx is not None:
                    venue_counts = _parse_four_num_line(ps[v_idx])
                career_counts = _parse_four_num_line(ps[4])

        # cs-recCond の 4行: 良, 稍重, 重, 不良
        cond_counts_map: dict[str, tuple[int, int, int, int] | None] = {}
        cond_td = tr.find("td", class_="cs-recCond")
        if cond_td:
            ps = cond_td.find_all("p")
            for idx, cname in enumerate(("良", "稍重", "重", "不良")):
                if idx < len(ps):
                    cond_counts_map[cname] = _parse_four_num_line(ps[idx])

        # cs-recJky1 (mk-kwc) の 3行: 今回騎手, 前回騎手, 全成績
        jk_horse_counts = None
        kwc_td = tr.find("td", class_="mk-kwc")
        if kwc_td:
            ps = kwc_td.find_all("p")
            if len(ps) >= 1:
                jk_horse_counts = _parse_four_num_line(ps[0])

        # 過去5走 (cs-z1 〜 cs-z5)
        for z_idx in range(1, 6):
            z_td = tr.find("td", class_=f"cs-z{z_idx}")
            if z_td is not None:
                parsed_run = _parse_past_run_cell(
                    z_td,
                    run_order=z_idx,
                    horse_number=horse_number,
                    horse_id=horse_id,
                    horse_name=horse_name,
                )
                if parsed_run is not None:
                    past_rows.append(parsed_run)

        runner_rows.append(
            {
                "bracket_number": current_bracket,
                "horse_number": horse_number,
                "is_scratched": is_scratched,
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex": sex,
                "age": age,
                "jockey_short": jockey_short,
                "trainer_short": trainer_short,
                "weight_carried": weight_carried,
                "horse_weight": horse_weight,
                "horse_weight_diff": horse_weight_diff,
                "win_odds": win_odds,
                "_career_counts": career_counts,
                "_venue_counts": venue_counts,
                "_cond_counts_map": cond_counts_map,
                "_jk_horse_counts": jk_horse_counts,
            }
        )

    runners_df = pd.DataFrame(runner_rows)
    past_df = pd.DataFrame(past_rows)
    active_count = int((~runners_df["is_scratched"]).sum()) if not runners_df.empty else 0

    race_meta = {
        "race_id": race_id,
        "race_date": race_date,
        "venue": venue,
        "race_number": race_number,
        "race_name": race_name,
        "surface": surface,
        "distance": distance,
        "course_inout": m_io.group(1) if m_io else "",
        "turn_direction": turn_direction,
        "num_runners": active_count,
        "total_listed": int(len(runners_df)),
        "scratched_count": int(runners_df["is_scratched"].sum()) if not runners_df.empty else 0,
        "post_time": post_time,
        "subtitle": subtitle,
        "source_url": source_url or "",
    }
    return race_meta, runners_df, past_df


def _lookup_time_baseline(
    ref_stats: dict[str, Any],
    venue: str | None,
    surface: str | None,
    distance: float,
    track_condition: str | None,
) -> tuple[float, float] | None:
    if not venue or not surface or pd.isna(distance):
        return None
    d_int = int(round(distance))
    if track_condition:
        exact = ref_stats["time_exact"].get((venue, surface, d_int, track_condition))
        if exact is not None:
            return exact
        fb = ref_stats["time_fallback"].get((surface, d_int, track_condition))
        if fb is not None:
            return fb
    return ref_stats["time_vd"].get((venue, surface, d_int))


_VARIANT_KANJI_TRANS = str.maketrans("邉邊齋齊髙澤廣國櫻濱", "辺辺斎斎高沢広国桜浜")


def _normalize_person_str(name: str) -> str:
    return _clean_text(name).replace(" ", "").replace("　", "").translate(_VARIANT_KANJI_TRANS)


def _resolve_person_name(short_name: str, prefix_map: dict[str, str], rate_dict: dict[str, Any]) -> str:
    """南関の3文字略称（例: '達城龍', '佐々洋', '渡邉和', '田中人'）を誤マッチなしでDBの氏名へ照合する."""
    raw_clean = _clean_text(short_name).replace(" ", "").replace("　", "")
    if not raw_clean:
        return ""
    if raw_clean in rate_dict:
        return raw_clean

    norm_short = _normalize_person_str(raw_clean)

    # 1. 異体字正規化後の完全一致・3文字以上前方一致
    best_name: str | None = None
    best_runs = -1.0
    for full_name, st_dict in rate_dict.items():
        norm_full = _normalize_person_str(full_name)
        runs = float(st_dict.get("runs", 0.0))
        if norm_full == norm_short:
            return full_name
        if len(norm_short) >= 3 and norm_full.startswith(norm_short):
            if runs > best_runs:
                best_runs = runs
                best_name = full_name
    if best_name is not None:
        return best_name

    # 2. 姓2文字 + 名1文字の省略形 (例: 佐々洋 -> 佐々木洋, 田中人 -> 田中正人, 渡邉和 -> 渡辺和雄)
    if len(norm_short) >= 3:
        surname2 = norm_short[:2]
        given_char = norm_short[2]
        for full_name, st_dict in rate_dict.items():
            norm_full = _normalize_person_str(full_name)
            runs = float(st_dict.get("runs", 0.0))
            if norm_full.startswith(surname2) and given_char in norm_full[2:]:
                if runs > best_runs:
                    best_runs = runs
                    best_name = full_name
        if best_name is not None:
            return best_name

    # 誤マッチ防止のため2文字のみでの安易な紐づけは行わず、元の略称を返す（統計は未登録扱い）
    return raw_clean


def build_live_race_features(
    race_meta: dict[str, Any],
    runners_df: pd.DataFrame,
    past_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    track_condition: str = "良",
    weather: str = "晴",
) -> pd.DataFrame:
    """南関出馬表パース結果と過去統計ルックアップから、学習時と同一の88特徴量DataFrameを構築する."""
    active_runners = runners_df[~runners_df["is_scratched"]].copy().reset_index(drop=True)
    if active_runners.empty:
        raise NankanFetchError("出走可能な馬が0頭です。")

    race_date_str = race_meta["race_date"]
    race_dt = pd.to_datetime(race_date_str, format="%Y-%m-%d", errors="coerce")
    venue = race_meta["venue"]
    surface = race_meta["surface"]
    distance = float(race_meta["distance"])
    dist_bucket = str(assign_distance_bucket(pd.Series([distance])).iloc[0])
    turn = race_meta["turn_direction"]
    num_runners = int(len(active_runners))

    rows: list[dict[str, Any]] = []
    for _, r in active_runners.iterrows():
        h_num = int(r["horse_number"])
        h_id = str(r["horse_id"])
        h_name = str(r["horse_name"])

        # 当該馬の過去走（直近順: run_order 1..5）
        if not past_df.empty:
            hp = past_df[past_df["horse_number"] == h_num].sort_values("run_order").copy()
        else:
            hp = pd.DataFrame()

        # 過去走スピード指数・タイム差・通過位置比率の計算
        speed_indices: list[float] = []
        time_diffs: list[float] = []
        same_vd_diffs: list[float] = []
        early_ratios: list[float] = []
        late_ratios: list[float] = []
        front2_flags: list[float] = []

        for _, pr in hp.iterrows():
            p_time = pr["past_finish_time_sec"]
            p_v = pr["past_venue"]
            p_s = pr["past_surface"]
            p_d = pr["past_distance"]
            p_tc = pr["past_track_condition"]
            if pd.notna(p_time):
                bl = _lookup_time_baseline(ref_stats, p_v, p_s, p_d, p_tc)
                if bl is not None:
                    mu, sd = bl
                    time_diffs.append(float(p_time - mu))
                    speed_indices.append(float(50.0 - 10.0 * (p_time - mu) / sd))
                if p_v == venue and p_s == surface and pd.notna(p_d) and int(round(p_d)) == int(round(distance)):
                    bl_vd = ref_stats["time_vd"].get((venue, surface, int(round(distance))))
                    if bl_vd is not None:
                        same_vd_diffs.append(float(p_time - bl_vd[0]))

            # コーナー通過順位比率
            p_corners = pr["past_corner_positions"]
            p_nr = pr["past_num_runners"]
            if p_corners and pd.notna(p_nr):
                c_parts = [int(x) for x in str(p_corners).split("-") if x.isdigit()]
                if c_parts:
                    denom = max(float(p_nr) - 1.0, 1.0)
                    early_ratios.append(float(np.clip((c_parts[0] - 1.0) / denom, 0.0, 1.0)))
                    late_ratios.append(float(np.clip((c_parts[-1] - 1.0) / denom, 0.0, 1.0)))
                    front2_flags.append(1.0 if c_parts[0] <= 2 else 0.0)

        def _nanmean(vals: list[float] | pd.Series, k: int | None = None) -> float:
            s = pd.to_numeric(pd.Series(vals), errors="coerce")
            if k is not None:
                s = s.iloc[:k]
            s = s.dropna()
            return float(s.mean()) if not s.empty else float("nan")

        # 過去5走ベース数値
        pos_s = pd.to_numeric(hp["past_finish_position"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        nr_s = pd.to_numeric(hp["past_num_runners"], errors="coerce").clip(lower=1.0) if not hp.empty else pd.Series(dtype=float)
        fpct_s = pos_s / nr_s if not hp.empty else pd.Series(dtype=float)
        mg_s = pd.to_numeric(hp["past_margin_sec"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        tm_s = pd.to_numeric(hp["past_finish_time_sec"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        l3f_s = pd.to_numeric(hp["past_last_3f_sec"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        l3fr_s = pd.to_numeric(hp["past_last3f_rank"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        hw_s = pd.to_numeric(hp["past_horse_weight"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        wc_s = pd.to_numeric(hp["past_weight_carried"], errors="coerce") if not hp.empty else pd.Series(dtype=float)
        dist_s = pd.to_numeric(hp["past_distance"], errors="coerce") if not hp.empty else pd.Series(dtype=float)

        last1_pos = float(pos_s.iloc[0]) if len(pos_s) >= 1 and pd.notna(pos_s.iloc[0]) else float("nan")
        last3_pos = _nanmean(pos_s, 3)
        last5_pos = _nanmean(pos_s, 5)
        last1_mg = float(mg_s.iloc[0]) if len(mg_s) >= 1 and pd.notna(mg_s.iloc[0]) else float("nan")
        last3_mg = _nanmean(mg_s, 3)
        last5_mg = _nanmean(mg_s, 5)

        # 前走からの日数・斤量差・距離差
        days_since = float("nan")
        if not hp.empty and pd.notna(race_dt):
            prev_dt = pd.to_datetime(hp["past_race_date"].iloc[0], format="%Y-%m-%d", errors="coerce")
            if pd.notna(prev_dt):
                days_since = float((race_dt - prev_dt).days)
        is_long_layoff = float(days_since >= 90.0) if pd.notna(days_since) else float("nan")

        wc_diff = (
            float(r["weight_carried"] - wc_s.iloc[0])
            if pd.notna(r["weight_carried"]) and len(wc_s) >= 1 and pd.notna(wc_s.iloc[0])
            else float("nan")
        )
        dist_diff = (
            float(distance - dist_s.iloc[0])
            if len(dist_s) >= 1 and pd.notna(dist_s.iloc[0])
            else float("nan")
        )

        # 馬体重コンディション
        hw = r["horse_weight"]
        hwd = r["horse_weight_diff"]
        prev_hw_implied = hw - hwd if (pd.notna(hw) and pd.notna(hwd)) else float("nan")
        hwd_rate = float(hwd / prev_hw_implied) if (pd.notna(prev_hw_implied) and prev_hw_implied > 0) else float("nan")
        past_avg_hw = _nanmean(hw_s)
        hw_diff_avg = float(hw - past_avg_hw) if (pd.notna(hw) and pd.notna(past_avg_hw)) else float("nan")

        # 通算・条件別成績（公式テーブルがあれば優先、無い条件は過去5走から集計）
        career_runs, career_win_rate, career_top3_rate = _counts_to_stats(r["_career_counts"])
        if pd.isna(career_runs):
            valid_p = pos_s.dropna()
            career_runs = float(len(valid_p))
            career_win_rate = float((valid_p == 1).mean()) if len(valid_p) > 0 else float("nan")
            career_top3_rate = float((valid_p <= 3).mean()) if len(valid_p) > 0 else float("nan")

        venue_runs, venue_win_rate, venue_top3_rate = _counts_to_stats(r["_venue_counts"])
        cond_counts = (r["_cond_counts_map"] or {}).get(track_condition)
        tc_runs, tc_win_rate, tc_top3_rate = _counts_to_stats(cond_counts)
        jkh_runs, jkh_win_rate, jkh_top3_rate = _counts_to_stats(r["_jk_horse_counts"])

        def _past5_cond_stats(mask: pd.Series) -> tuple[float, float, float]:
            if hp.empty:
                return 0.0, float("nan"), float("nan")
            sub_p = pos_s[mask].dropna()
            cnt = float(len(sub_p))
            if cnt <= 0:
                return 0.0, float("nan"), float("nan")
            return cnt, float((sub_p == 1).mean()), float((sub_p <= 3).mean())

        if not hp.empty:
            p_buckets = assign_distance_bucket(hp["past_distance"])
            p_turns = hp["past_venue"].map(ALL_VENUE_TURN)
            db_runs, db_wr, db_t3 = _past5_cond_stats(p_buckets == dist_bucket)
            sf_runs, sf_wr, sf_t3 = _past5_cond_stats(hp["past_surface"] == surface)
            tn_runs, tn_wr, tn_t3 = _past5_cond_stats(p_turns == turn)
            if pd.isna(venue_runs):
                venue_runs, venue_win_rate, venue_top3_rate = _past5_cond_stats(hp["past_venue"] == venue)
            if pd.isna(tc_runs):
                tc_runs, tc_win_rate, tc_top3_rate = _past5_cond_stats(hp["past_track_condition"] == track_condition)
        else:
            db_runs, db_wr, db_t3 = 0.0, float("nan"), float("nan")
            sf_runs, sf_wr, sf_t3 = 0.0, float("nan"), float("nan")
            tn_runs, tn_wr, tn_t3 = 0.0, float("nan"), float("nan")

        # 騎手・調教師の過去成績（南関4場ローカルDBルックアップ＋3文字略称解決）
        jockey_full = _resolve_person_name(
            str(r["jockey_short"]),
            ref_stats["jockey_prefix_map"],
            ref_stats["jockey_all"],
        )
        trainer_full = _resolve_person_name(
            str(r["trainer_short"]),
            ref_stats["trainer_prefix_map"],
            ref_stats["trainer_all"],
        )
        jk_all = ref_stats["jockey_all"].get(jockey_full, {})
        jk_ven = ref_stats["jockey_venue"].get((jockey_full, venue), {})
        jk_dst = ref_stats["jockey_dist"].get((jockey_full, dist_bucket), {})
        tr_all = ref_stats["trainer_all"].get(trainer_full, {})

        best_pos = float(pos_s.dropna().min()) if not pos_s.dropna().empty else float("nan")
        if r["_career_counts"] is not None:
            c1, c2, c3, _ = r["_career_counts"]
            if c1 > 0:
                best_pos = 1.0
            elif c2 > 0 and (pd.isna(best_pos) or best_pos > 2.0):
                best_pos = 2.0
            elif c3 > 0 and (pd.isna(best_pos) or best_pos > 3.0):
                best_pos = 3.0

        rows.append(
            {
                # レース・馬メタ情報
                "race_id": race_meta["race_id"],
                "race_date": race_date_str,
                "venue": venue,
                "race_number": race_meta["race_number"],
                "race_name": race_meta["race_name"],
                "surface": surface,
                "distance": distance,
                "effective_turn": turn,
                "track_condition": track_condition,
                "weather": weather,
                "num_runners": float(num_runners),
                "horse_id": h_id,
                "horse_name": h_name,
                "bracket_number": float(r["bracket_number"]),
                "horse_number": float(h_num),
                "horse_number_ratio": float(h_num / max(num_runners, 1)),
                "sex": r["sex"],
                "age": float(r["age"]) if pd.notna(r["age"]) else float("nan"),
                "jockey_name": jockey_full or str(r["jockey_short"]),
                "trainer_name": trainer_full or str(r["trainer_short"]),
                "weight_carried": float(r["weight_carried"]) if pd.notna(r["weight_carried"]) else float("nan"),
                "weight_carried_diff_from_prev": wc_diff,
                "distance_bucket": dist_bucket,
                "distance_change_from_prev": dist_diff,
                "win_odds": r["win_odds"],  # 参考表示専用（特徴量には未使用）
                # A. 馬の能力
                "horse_prev_races_count": career_runs,
                "horse_last1_finish_pos": last1_pos,
                "horse_last3_avg_finish_pos": last3_pos,
                "horse_last5_avg_finish_pos": last5_pos,
                "horse_last3_avg_finish_pct": _nanmean(fpct_s, 3),
                "horse_last5_avg_finish_pct": _nanmean(fpct_s, 5),
                "horse_last1_margin_sec": last1_mg,
                "horse_last3_avg_margin_sec": last3_mg,
                "horse_last5_avg_margin_sec": last5_mg,
                "horse_last1_time_sec": float(tm_s.iloc[0]) if len(tm_s) >= 1 and pd.notna(tm_s.iloc[0]) else float("nan"),
                "horse_last3_avg_last3f": _nanmean(l3f_s, 3),
                "horse_last5_avg_last3f": _nanmean(l3f_s, 5),
                "horse_best_finish_pos": best_pos,
                "horse_win_rate": career_win_rate,
                "horse_top3_rate": career_top3_rate,
                "horse_recent_trend_pos": float(last1_pos - last3_pos) if (pd.notna(last1_pos) and pd.notna(last3_pos)) else float("nan"),
                "horse_recent_trend_margin": float(last1_mg - last3_mg) if (pd.notna(last1_mg) and pd.notna(last3_mg)) else float("nan"),
                # B. スピード能力
                "horse_last1_speed_index": speed_indices[0] if len(speed_indices) >= 1 else float("nan"),
                "horse_last3_avg_speed_index": _nanmean(speed_indices, 3),
                "horse_last5_avg_speed_index": _nanmean(speed_indices, 5),
                "horse_best_speed_index": float(np.max(speed_indices)) if speed_indices else float("nan"),
                "horse_last3_avg_time_diff_vs_std": _nanmean(time_diffs, 3),
                "horse_same_venue_dist_avg_time_diff": _nanmean(same_vd_diffs),
                "horse_last1_last3f_rank": float(l3fr_s.iloc[0]) if len(l3fr_s) >= 1 and pd.notna(l3fr_s.iloc[0]) else float("nan"),
                "horse_last3_avg_last3f_rank": _nanmean(l3fr_s, 3),
                "horse_last5_avg_last3f_rank": _nanmean(l3fr_s, 5),
                # C. コース・距離適性
                "horse_dist_bucket_runs": db_runs,
                "horse_dist_bucket_win_rate": db_wr,
                "horse_dist_bucket_top3_rate": db_t3,
                "horse_surface_runs": sf_runs,
                "horse_surface_win_rate": sf_wr,
                "horse_surface_top3_rate": sf_t3,
                "horse_venue_runs": venue_runs,
                "horse_venue_win_rate": venue_win_rate,
                "horse_venue_top3_rate": venue_top3_rate,
                "horse_turn_runs": tn_runs,
                "horse_turn_win_rate": tn_wr,
                "horse_turn_top3_rate": tn_t3,
                "horse_track_cond_runs": tc_runs,
                "horse_track_cond_win_rate": tc_win_rate,
                "horse_track_cond_top3_rate": tc_top3_rate,
                # D. 脚質（レース全体の想定ペースは下で一括算出）
                "horse_past_early_pos_ratio": _nanmean(early_ratios, 5),
                "horse_past_late_pos_ratio": _nanmean(late_ratios, 5),
                "horse_past_front2_rate": _nanmean(front2_flags, 5),
                # E. 馬体重・コンディション
                "horse_weight": float(hw) if pd.notna(hw) else float("nan"),
                "horse_weight_diff": float(hwd) if pd.notna(hwd) else float("nan"),
                "horse_weight_diff_rate": hwd_rate,
                "horse_weight_diff_from_avg": hw_diff_avg,
                "days_since_last_race": days_since,
                "is_long_layoff": is_long_layoff,
                # F. 騎手・調教師
                "jockey_past_runs": jk_all.get("runs", 0.0),
                "jockey_past_win_rate": jk_all.get("win_rate", float("nan")),
                "jockey_past_top3_rate": jk_all.get("top3_rate", float("nan")),
                "jockey_venue_runs": jk_ven.get("runs", 0.0),
                "jockey_venue_win_rate": jk_ven.get("win_rate", float("nan")),
                "jockey_venue_top3_rate": jk_ven.get("top3_rate", float("nan")),
                "jockey_dist_runs": jk_dst.get("runs", 0.0),
                "jockey_dist_win_rate": jk_dst.get("win_rate", float("nan")),
                "jockey_dist_top3_rate": jk_dst.get("top3_rate", float("nan")),
                "trainer_past_runs": tr_all.get("runs", 0.0),
                "trainer_past_win_rate": tr_all.get("win_rate", float("nan")),
                "trainer_past_top3_rate": tr_all.get("top3_rate", float("nan")),
                "jockey_horse_past_runs": jkh_runs if pd.notna(jkh_runs) else 0.0,
                "jockey_horse_past_win_rate": jkh_win_rate,
                "jockey_horse_past_top3_rate": jkh_top3_rate,
            }
        )

    feat_df = pd.DataFrame(rows)

    # レース全体の脚質・想定ペース・相性を race_pace.py と同一ロジックで一括算出
    feat_df["running_style"] = classify_running_style(
        feat_df["horse_past_early_pos_ratio"],
        feat_df["horse_past_front2_rate"],
    )
    nige_cnt = int((feat_df["running_style"] == "逃げ").sum())
    senko_cnt = int((feat_df["running_style"] == "先行").sum())
    front_ratio = float((nige_cnt + senko_cnt) / max(num_runners, 1))
    pace_score = float((2.0 * nige_cnt + 1.0 * senko_cnt) / max(num_runners, 1))

    if nige_cnt >= 3 or (nige_cnt >= 2 and front_ratio >= 0.45):
        expected_pace = "ハイ"
    elif nige_cnt == 0 and front_ratio <= 0.25:
        expected_pace = "スロー"
    else:
        expected_pace = "ミドル"

    feat_df["race_nige_count"] = nige_cnt
    feat_df["race_senko_count"] = senko_cnt
    feat_df["race_front_runner_ratio"] = front_ratio
    feat_df["expected_pace_score"] = pace_score
    feat_df["expected_pace"] = expected_pace
    feat_df["pace_style_compatibility"] = [
        PACE_STYLE_COMPATIBILITY_MAP.get((expected_pace, st), np.nan)
        for st in feat_df["running_style"]
    ]

    # G. レース内相対評価（学習時と同一ロジックでメンバー内Z値・最上位差・順位比を付与）
    feat_df = add_race_relative_features(feat_df, race_id_col="race_id")

    # 全特徴量が漏れなく揃っていることを保証
    missing_cols = [c for c in ALL_FEATURE_COLUMNS if c not in feat_df.columns]
    if missing_cols:
        raise RuntimeError(f"ライブ特徴量に欠落列があります: {missing_cols}")

    return feat_df
