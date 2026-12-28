"""
3단계 핵심 모듈: RT-DETR-v2 `typeset_box` 기반 한국어 만화 식자 모듈
(만화 전용 무료 폰트 자동 설치 + 2-Pass 페이지 내 폰트 크기 균일화 + 전체 배율/개별 크기 오버라이드)

[핵심 동작 방식]
1. 만화 전용 무료 상업용 한국어 폰트 자동 설치 (`fonts/`):
   - `NanumSquareRoundB.ttf` (나눔스퀘어라운드 Bold — 기본 추천)
   - `Jua-Regular.ttf` (배달의민족 주아체)
   - `Gaegu-Bold.ttf` (개구체 Bold)
   다운로드 실패(오프라인 등) 시 OS 기본 한국어 폰트로 안전하게 폴백합니다.
2. 2-Pass 페이지 내 폰트 크기 균일화:
   - 1단계: 페이지 내 모든 일반 대사(`text_bubble`)의 최대 가능 폰트 크기(`raw_size`)를 측정합니다.
   - 2단계: `raw_size`의 중앙값(`median`) × `font_scale`을 페이지 기준 크기(`base_size`)로 삼습니다.
   - 3단계: 각 말풍선 크기를 `[0.85 * base_size ~ 1.15 * base_size]` 범위로 균일화하되,
            작은 말풍선이 테두리를 넘지 않도록 `raw_size`를 절대 초과하지 않게 보호합니다.
3. 엄격한 `draw.multiline_textbbox` + `anchor="mm"` 정중앙 렌더링:
   - `typeset_box` 밖으로 단 1픽셀도 넘치지 않도록 보장합니다.
   - 번역문을 비워두면 해당 말풍선은 식자를 건너뜁니다(편집 시 식자 제외 기능).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_module import (
    DEFAULT_OUTPUTS_DIR,
    LABEL_TEXT_BUBBLE,
    LABEL_TEXT_FREE,
    PROJECT_ROOT,
    _imread_unicode,
    _imwrite_unicode,
    classify_margin_type,
)
from modules.translate_module import TranslatedBlock, TranslationResult


# ==============================================================================
# 기본 경로, 만화 전용 무료 한국어 폰트 자동 다운로드 & OS 폰트 탐색
# ==============================================================================
DEFAULT_FONTS_DIR = PROJECT_ROOT / "fonts"

# 무료 상업용 만화 한국어 폰트 목록 (스타일별 자동 다운로드 + 우선순위 순)
DEFAULT_MANGA_FONTS: List[Tuple[str, str]] = [
    (
        "NanumSquareRoundB.ttf",
        "https://raw.githubusercontent.com/innks/NanumSquareRound/master/NanumSquareRoundB.ttf",
    ),
    (
        "Jua-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/jua/Jua-Regular.ttf",
    ),
    (
        "Pretendard-SemiBold.otf",
        "https://github.com/orioncactus/pretendard/raw/v1.3.9/packages/pretendard/dist/public/static/Pretendard-SemiBold.otf",
    ),
    (
        "BlackHanSans-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/blackhansans/BlackHanSans-Regular.ttf",
    ),
    (
        "NanumBrushScript-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/nanumbrushscript/NanumBrushScript-Regular.ttf",
    ),
    (
        "NanumPenScript-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/nanumpenscript/NanumPenScript-Regular.ttf",
    ),
    (
        "DoHyeon-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/dohyeon/DoHyeon-Regular.ttf",
    ),
    (
        "GowunBatang-Bold.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/gowunbatang/GowunBatang-Bold.ttf",
    ),
    (
        "Gaegu-Bold.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/gaegu/Gaegu-Bold.ttf",
    ),
]

# 스타일별 수동 추가 커스텀 폰트 우선 키워드 (눈누 등에서 받은 폰트를 fonts/에 넣으면 최우선 매핑)
STYLE_CUSTOM_FONT_KEYWORDS: Dict[str, List[str]] = {
    "dialogue": [],
    "shout": ["komacon", "gmarketsansbold", "gmarketsans"],
    "sfx_heavy": ["hs봄바람", "hsbombaram", "조선궁서", "chosungs", "komacon"],
    "sfx_soft": ["고딩", "goding", "둘기마요", "강원교육새음"],
    "title": ["빛의계승자", "heiroflight", "maruburi", "조선굴림"],
}

# 스타일별 자동 다운로드 기본 폰트 우선순위
STYLE_DEFAULT_FONT_FILES: Dict[str, List[str]] = {
    "dialogue": ["NanumSquareRoundB.ttf", "Pretendard-SemiBold.otf", "Jua-Regular.ttf"],
    "shout": ["BlackHanSans-Regular.ttf", "DoHyeon-Regular.ttf"],
    "sfx_heavy": ["NanumBrushScript-Regular.ttf", "BlackHanSans-Regular.ttf"],
    "sfx_soft": ["NanumPenScript-Regular.ttf", "Gaegu-Bold.ttf"],
    "title": ["DoHyeon-Regular.ttf", "GowunBatang-Bold.ttf"],
}


def resolve_style_fonts(
    fonts_dir: str | Path = DEFAULT_FONTS_DIR,
    overrides: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, str]:
    """
    5가지 스타일(`dialogue`, `shout`, `sfx_heavy`, `sfx_soft`, `title`)에 대한 실제 폰트 경로 맵을 반환합니다.
    우선순위: 1) UI 사용자 지정 오버라이드 → 2) `fonts/` 내 수동 커스텀 폰트 키워드 매칭 → 3) 자동 다운로드 기본 폰트 → 4) 시스템 폴백.
    """
    fdir = Path(fonts_dir)
    valid_exts = {".ttf", ".otf", ".ttc"}
    local_fonts: List[Path] = []
    if fdir.is_dir():
        local_fonts = sorted(
            p for p in fdir.iterdir()
            if p.is_file() and p.suffix.lower() in valid_exts and p.stat().st_size > 10_000
        )

    fallback_font = find_default_korean_font(fonts_dir)
    result: Dict[str, str] = {}

    for style_key in ("dialogue", "shout", "sfx_heavy", "sfx_soft", "title"):
        chosen: Optional[str] = None

        # 1) 사용자 명시 오버라이드
        if overrides and overrides.get(style_key):
            cand = Path(str(overrides[style_key]))
            if cand.is_file():
                chosen = str(cand)

        # 2) fonts/ 내 수동 추가 커스텀 폰트 키워드 최우선 매칭
        if not chosen:
            keywords = STYLE_CUSTOM_FONT_KEYWORDS.get(style_key, [])
            for kw in keywords:
                kw_low = kw.lower()
                for lf in local_fonts:
                    if kw_low in lf.name.lower():
                        chosen = str(lf)
                        break
                if chosen:
                    break

        # 3) 자동 다운로드 기본 폰트
        if not chosen:
            for fname in STYLE_DEFAULT_FONT_FILES.get(style_key, []):
                cand = fdir / fname
                if cand.is_file() and cand.stat().st_size > 10_000:
                    chosen = str(cand)
                    break

        result[style_key] = chosen or fallback_font

    return result

SYSTEM_KOREAN_FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\NanumGothicBold.ttf",
    r"C:\Windows\Fonts\Hancom Gothic Bold.ttf",
    r"C:\Windows\Fonts\NanumGothic.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    # macOS
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/Library/Fonts/NanumGothicBold.ttf",
    "/Library/Fonts/NanumGothic.ttf",
    # Linux
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
]

_TRAILING_PUNCT_RE = re.compile(r"^[?!.,~…·:;\)\]\}]+$")


def ensure_default_manga_fonts(fonts_dir: str | Path = DEFAULT_FONTS_DIR, timeout: int = 12) -> List[str]:
    """
    `fonts/` 폴더에 만화 전용 무료 한국어 폰트가 없으면 자동으로 다운로드합니다.
    네트워크 오류나 오프라인 환경에서도 예외를 발생시키지 않고 안전하게 폴백합니다.
    """
    fdir = Path(fonts_dir)
    try:
        fdir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return []
    downloaded: List[str] = []

    for filename, url in DEFAULT_MANGA_FONTS:
        target = fdir / filename
        if target.is_file() and target.stat().st_size > 10_000:
            continue
        try:
            print(f"[Fonts] 만화용 한국어 폰트 다운로드 중: {filename} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) > 10_000:
                target.write_bytes(data)
                downloaded.append(str(target))
                print(f"[Fonts] 다운로드 완료: {target}")
        except Exception as exc:
            print(f"[Fonts] '{filename}' 다운로드 건너뜀 (오프라인/실패 — 기본 폰트 폴백): {exc}")

    return downloaded


_INVISIBLE_CTRL_RE = re.compile(r"[\r\t\u200b\u200c\u200d\ufeff\u2060\x00-\x08\x0b\x0c\x0e-\x1f]")
_DECOR_BULLET_RE = re.compile(r"[□■☐☑☒※▶▷◀◁●○◆◇▪▫★☆♥♡♪♫△▽▲▼◎◯]+")
_FONT_CMAP_CACHE: Dict[str, Optional[set]] = {}


def _is_hangul_char(ch: str) -> bool:
    code = ord(ch)
    return (0xAC00 <= code <= 0xD7A3) or (0x3131 <= code <= 0x318E)


def _get_font_cmap(font_path: str) -> Optional[set]:
    """`fontTools.ttLib.TTFont`의 `getBestCmap()`을 폰트별 1회 캐싱해 반환합니다."""
    key = str(Path(font_path).resolve()) if Path(font_path).is_file() else str(font_path)
    if key in _FONT_CMAP_CACHE:
        return _FONT_CMAP_CACHE[key]
    try:
        from fontTools.ttLib import TTFont

        with TTFont(key, fontNumber=0, lazy=True) as tt:
            cmap = tt.getBestCmap()
            result = set(cmap.keys()) if cmap else None
    except Exception:
        result = None
    _FONT_CMAP_CACHE[key] = result
    return result


def _resolve_hangul_fallback_font(fonts_dir: str | Path = DEFAULT_FONTS_DIR) -> str:
    """한글 음절 미지원 폰트 감지 시 안전하게 폴백할 표준 한글 폰트 경로를 반환합니다."""
    cand = Path(fonts_dir) / "NanumSquareRoundB.ttf"
    if cand.is_file() and cand.stat().st_size > 10_000:
        return str(cand)
    for sys_f in (r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf"):
        if Path(sys_f).is_file():
            return sys_f
    return find_default_korean_font(fonts_dir)


def filter_unsupported_glyphs(text: str, font_path: str) -> Tuple[str, bool]:
    """
    폰트의 cmap 테이블에 없는 문자를 사전 제거해 `□`(tofu) 출력을 원천 차단합니다.
    반환: `(정제된_문자열, 한글_폴백_필요여부)`
    """
    cmap = _get_font_cmap(font_path)
    if not cmap or not text:
        return text, False

    needs_hangul_fallback = False
    out_chars: List[str] = []
    for ch in text:
        if ch in (" ", "\n"):
            out_chars.append(ch)
            continue
        if ord(ch) in cmap:
            out_chars.append(ch)
        elif _is_hangul_char(ch):
            needs_hangul_fallback = True
            out_chars.append(ch)
        else:
            # cmap에 없는 특수기호·이모지·미지원 문자는 □ 대신 안전하게 제거
            continue

    cleaned = "\n".join(re.sub(r" {2,}", " ", ln).strip() for ln in "".join(out_chars).split("\n"))
    return cleaned.strip(), needs_hangul_fallback


def _sanitize_manga_text(text: str) -> str:
    """폰트 깨짐(□)을 유발할 수 있는 제어문자·장식 특수기호·일본어 전각 기호를 안전한 문자로 정규화합니다."""
    text = _INVISIBLE_CTRL_RE.sub("", str(text or "")).replace("\u00a0", " ")
    replacements = {
        "～": "~",
        "〜": "~",
        "…": "...",
        "‥": "..",
        "・": " ",
        "•": " ",
        "！？": "!?",
        "？！": "?!",
        "⁉": "!?",
        "⁈": "?!",
        "‼": "!!",
        "―": "-",
        "—": "-",
        "「": '"',
        "」": '"',
        "『": "'",
        "』": "'",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = _DECOR_BULLET_RE.sub("", text)
    text = re.sub(r"\s+([?!.,~]+)", r"\1", text)
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def _tokenize_words_keep_punct(paragraph: str) -> List[str]:
    """어절(띄어쓰기) 단위로 분리하되, 단독 문장부호는 앞 어절에 결합합니다."""
    raw_tokens = [tok for tok in paragraph.strip().split(" ") if tok]
    if not raw_tokens:
        return []

    merged: List[str] = []
    for tok in raw_tokens:
        if merged and _TRAILING_PUNCT_RE.match(tok):
            merged[-1] = merged[-1] + tok
        else:
            merged.append(tok)
    return merged


def list_available_korean_fonts(
    fonts_dir: str | Path = DEFAULT_FONTS_DIR,
    auto_download: bool = False,
) -> List[str]:
    """
    `fonts/` 폴더의 `.ttf`/`.otf` 폰트를 최우선(기본 추천 폰트 순)으로 반환하고,
    이어서 OS 기본 한국어 시스템 폰트 경로를 반환합니다.
    """
    if auto_download:
        ensure_default_manga_fonts(fonts_dir)

    found: List[str] = []
    valid_exts = {".ttf", ".otf", ".ttc"}
    fdir = Path(fonts_dir)

    if fdir.is_dir():
        # 1순위: 추천 만화 폰트 순서대로 우선 배치 (NanumSquareRoundB가 맨 앞)
        for pref_name, _ in DEFAULT_MANGA_FONTS:
            pref_path = fdir / pref_name
            if pref_path.is_file() and pref_path.stat().st_size > 10_000:
                found.append(str(pref_path))

        # 2순위: 사용자가 fonts/ 폴더에 직접 넣은 기타 .ttf / .otf 폰트
        for p in sorted(fdir.iterdir()):
            if p.is_file() and p.suffix.lower() in valid_exts and str(p) not in found:
                if p.stat().st_size > 10_000:
                    found.append(str(p))

    # 3순위: OS 시스템 한국어 폰트 폴백
    for sys_font in SYSTEM_KOREAN_FONT_CANDIDATES:
        if Path(sys_font).is_file() and sys_font not in found:
            found.append(sys_font)

    return found


def _normalize_for_dedup(text: str) -> str:
    """중복 대사 비교용 정규화: 공백 및 기본 문장부호(~, !, ?, ., , 등)를 제거합니다."""
    return re.sub(r"[\s~!?,.'\"…·\-()\[\]]+", "", str(text or "")).strip()


def _text_similarity(t1: str, t2: str) -> float:
    """두 텍스트의 정규화 유사도(0.0 ~ 1.0)를 계산합니다. 한쪽이 다른 쪽에 포함되면 1.0을 반환합니다."""
    s1 = _normalize_for_dedup(t1)
    s2 = _normalize_for_dedup(t2)
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    shorter, longer = (s1, s2) if len(s1) <= len(s2) else (s2, s1)
    if len(shorter) >= 2 and shorter in longer:
        return 1.0
    return float(difflib.SequenceMatcher(None, s1, s2).ratio())


def _bbox_ios(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """두 사각형의 겹친 면적 / 더 작은 사각형 면적(IoS, 0.0 ~ 1.0)을 반환합니다."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / min(area_a, area_b))


def deduplicate_translated_blocks(
    blocks: Sequence[Dict[str, Any]],
    cleaned_image_path: Optional[str | Path] = None,
    similarity_threshold: float = 0.70,
) -> List[Dict[str, Any]]:
    """
    번역 직후 근접 동일/유사 대사 중복 블록을 자동 삭제합니다.

    - 두 블록의 번역문(또는 OCR 원문) 유사도가 `similarity_threshold`(0.7) 이상이거나 한쪽이 포함되고,
    - 두 박스가 조금이라도 겹치거나, 중심 간 거리가 큰 쪽 박스의 대각선 길이 이내이거나,
      같은 흰색 말풍선 연결 성분 내부에 함께 위치하면 중복 탐지로 판정합니다.
    - 텍스트가 더 완전(정규화 길이 큼)하거나 박스 면적이 넓은 쪽 1개만 남기고 나머지는 제거합니다.
    """
    blk_list = [dict(b) for b in blocks]
    n = len(blk_list)
    if n <= 1:
        return blk_list

    # 선택적: 클린본 이미지가 있으면 같은 흰색 말풍선 연결 성분 여부도 함께 확인
    white_cc_map: Optional[np.ndarray] = None
    img_h = img_w = 0
    if cleaned_image_path and Path(cleaned_image_path).is_file():
        try:
            c_bgr = _imread_unicode(cleaned_image_path)
            img_h, img_w = c_bgr.shape[:2]
            c_gray = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY)
            _, white_cc_map = cv2.connectedComponents((c_gray >= 210).astype(np.uint8), connectivity=8)
        except Exception:
            white_cc_map = None

    def _get_box(b: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
        raw = b.get("bbox") or b.get("typeset_box")
        if not raw or len(raw) != 4:
            return None
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))

    def _get_cc_id(box: Tuple[float, float, float, float]) -> int:
        if white_cc_map is None or img_w <= 0 or img_h <= 0:
            return 0
        cx = max(0, min(img_w - 1, int(round(0.5 * (box[0] + box[2])))))
        cy = max(0, min(img_h - 1, int(round(0.5 * (box[1] + box[3])))))
        return int(white_cc_map[cy, cx])

    def _rank_key(b: Dict[str, Any], box: Tuple[float, float, float, float]) -> Tuple[int, float]:
        tr_len = len(_normalize_for_dedup(str(b.get("translated", b.get("text", "")))))
        area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        return (tr_len, area)

    dropped = [False] * n
    for i in range(n):
        if dropped[i]:
            continue
        box_i = _get_box(blk_list[i])
        if box_i is None:
            continue
        tr_i = str(blk_list[i].get("translated", blk_list[i].get("text", "")))
        orig_i = str(blk_list[i].get("original", blk_list[i].get("text", "")))
        cx_i, cy_i = 0.5 * (box_i[0] + box_i[2]), 0.5 * (box_i[1] + box_i[3])
        diag_i = math.hypot(box_i[2] - box_i[0], box_i[3] - box_i[1])
        cc_i = _get_cc_id(box_i)

        for j in range(i + 1, n):
            if dropped[j]:
                continue
            box_j = _get_box(blk_list[j])
            if box_j is None:
                continue
            tr_j = str(blk_list[j].get("translated", blk_list[j].get("text", "")))
            orig_j = str(blk_list[j].get("original", blk_list[j].get("text", "")))

            sim_tr = _text_similarity(tr_i, tr_j)
            sim_orig = _text_similarity(orig_i, orig_j) if (orig_i and orig_j) else 0.0
            sim = max(sim_tr, sim_orig)
            if sim < similarity_threshold:
                continue

            # 공간 근접성 검사: 박스 교차 OR 중심 거리 <= 큰 쪽 대각선 길이 OR 같은 흰색 말풍선 내부
            overlaps = (min(box_i[2], box_j[2]) > max(box_i[0], box_j[0])) and (
                min(box_i[3], box_j[3]) > max(box_i[1], box_j[1])
            )
            cx_j, cy_j = 0.5 * (box_j[0] + box_j[2]), 0.5 * (box_j[1] + box_j[3])
            diag_j = math.hypot(box_j[2] - box_j[0], box_j[3] - box_j[1])
            center_dist = math.hypot(cx_i - cx_j, cy_i - cy_j)
            close_by_diag = center_dist <= max(diag_i, diag_j)

            cc_j = _get_cc_id(box_j)
            same_bubble = (cc_i > 0 and cc_i == cc_j and center_dist <= max(diag_i, diag_j) * 1.5)

            if not (overlaps or close_by_diag or same_bubble):
                continue

            # 더 완전한 텍스트 / 넓은 박스 쪽 1개만 유지
            if _rank_key(blk_list[i], box_i) >= _rank_key(blk_list[j], box_j):
                keep_idx, drop_idx = i, j
            else:
                keep_idx, drop_idx = j, i

            dropped[drop_idx] = True
            k_id = blk_list[keep_idx].get("id", keep_idx + 1)
            d_id = blk_list[drop_idx].get("id", drop_idx + 1)
            k_txt = str(blk_list[keep_idx].get("translated", blk_list[keep_idx].get("text", "")))
            d_txt = str(blk_list[drop_idx].get("translated", blk_list[drop_idx].get("text", "")))
            print(
                f"[중복 대사 제거] id={d_id} ('{d_txt}') 삭제 ← id={k_id} ('{k_txt}') 유지 | sim={sim:.2f}",
                flush=True,
            )
            if drop_idx == i:
                break

    return [blk_list[k] for k in range(n) if not dropped[k]]


def find_default_korean_font(fonts_dir: str | Path = DEFAULT_FONTS_DIR) -> str:
    fonts = list_available_korean_fonts(fonts_dir, auto_download=False)
    if not fonts:
        raise FileNotFoundError(
            f"사용 가능한 한국어 폰트를 찾을 수 없습니다.\n"
            f"`{fonts_dir}` 폴더에 한국어 폰트 파일(.ttf 또는 .otf)을 넣어주세요."
        )
    return fonts[0]


# ==============================================================================
# 식자 결과 데이터 구조 및 원본 글자 색상/외곽선 자동 추출
# ==============================================================================
def rgb_to_hex(rgb: Sequence[int]) -> str:
    r = max(0, min(255, int(rgb[0])))
    g = max(0, min(255, int(rgb[1])))
    b = max(0, min(255, int(rgb[2])))
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hex_str: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not hex_str or not isinstance(hex_str, str):
        return None
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def extract_text_color_and_stroke(
    orig_bgr: np.ndarray,
    cleaned_bgr: np.ndarray,
    bbox: Sequence[int],
    is_text_free: bool = False,
    default_stroke_width: int = 2,
) -> Dict[str, Any]:
    """
    원본 이미지(`orig_bgr`)와 인페인팅 클린본(`cleaned_bgr`)의 픽셀 차이(`absdiff`)로
    원본 일본어 글자의 대표 색상(`text_color`)과 가독성 외곽선(`stroke_color`, `stroke_width`)을 추출합니다.

    - 채도(HSV S) < 40: 무채색으로 간주해 깔끔한 `#000000` 또는 `#FFFFFF`로 스냅
    - 채도(HSV S) >= 40: 추출된 원본 컬러 Hex 값(예: `#D92B2B`, `#1E64C8`) 그대로 유지
    """
    img_h, img_w = cleaned_bgr.shape[:2]
    x1 = max(0, min(img_w - 1, int(bbox[0])))
    y1 = max(0, min(img_h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(img_w, int(bbox[2])))
    y2 = max(y1 + 1, min(img_h, int(bbox[3])))

    if orig_bgr.shape[:2] != cleaned_bgr.shape[:2]:
        orig_bgr = cv2.resize(orig_bgr, (img_w, img_h), interpolation=cv2.INTER_AREA)

    orig_roi = orig_bgr[y1:y2, x1:x2]
    clean_roi = cleaned_bgr[y1:y2, x1:x2]
    if orig_roi.size == 0 or clean_roi.size == 0:
        return {"text_color": "#000000", "stroke_color": None, "stroke_width": 0}

    clean_gray = cv2.cvtColor(clean_roi, cv2.COLOR_BGR2GRAY)
    bg_luma = float(np.mean(clean_gray))

    # 1) 원본 vs 클린본 RGB absdiff로 글자 픽셀 마스크 추출
    diff = cv2.absdiff(orig_roi, clean_roi)
    diff_max = np.max(diff, axis=2)
    mask = (diff_max > 28).astype(np.uint8) * 255
    if np.count_nonzero(mask) < 12:
        mask = (diff_max > 15).astype(np.uint8) * 255

    if np.count_nonzero(mask) < 6:
        # 차이가 거의 없으면 배경 밝기 기준 흑/백 폴백
        if bg_luma < 120.0:
            return {"text_color": "#FFFFFF", "stroke_color": "#000000", "stroke_width": max(2, default_stroke_width)}
        if is_text_free and bg_luma <= 210.0:
            return {"text_color": "#000000", "stroke_color": "#FFFFFF", "stroke_width": max(2, default_stroke_width)}
        return {"text_color": "#000000", "stroke_color": None, "stroke_width": 0}

    # 2) 안티앨리어싱/외곽선 혼입 방지를 위해 1px erode (핵심 픽셀이 충분할 때만)
    kernel3 = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel3, iterations=1)
    core_mask = eroded if np.count_nonzero(eroded) >= 15 else mask

    core_pixels_bgr = orig_roi[core_mask > 0]
    med_bgr = np.median(core_pixels_bgr, axis=0)
    b_val, g_val, r_val = int(round(med_bgr[0])), int(round(med_bgr[1])), int(round(med_bgr[2]))

    hsv_px = cv2.cvtColor(np.uint8([[[b_val, g_val, r_val]]]), cv2.COLOR_BGR2HSV)[0, 0]
    sat, val = int(hsv_px[1]), int(hsv_px[2])

    # 3) 흑백/무채색 보정 (HSV S < 40) vs 컬러 유지 (S >= 40)
    if sat < 40:
        if val >= 150 and bg_luma < 140.0:
            text_rgb = (255, 255, 255)
        elif val < 140 or bg_luma >= 180.0:
            text_rgb = (0, 0, 0)
        else:
            text_rgb = (255, 255, 255)
    else:
        text_rgb = (r_val, g_val, b_val)

    text_hex = rgb_to_hex(text_rgb)
    text_luma = 0.299 * text_rgb[0] + 0.587 * text_rgb[1] + 0.114 * text_rgb[2]
    luma_diff = abs(text_luma - bg_luma)

    # 4) 외곽선(Stroke) 자동 매칭
    #    - 배경과 글자 명도 대비가 낮거나(luma_diff < 85),
    #    - text_free이고 배경이 밝은 흰색(bg_luma > 210)이 아닌 경우 외곽선 부여
    needs_stroke = (luma_diff < 85.0) or (is_text_free and bg_luma <= 210.0)
    stroke_hex: Optional[str] = None
    stroke_w = 0

    if needs_stroke:
        stroke_w = max(2, min(3, int(default_stroke_width)))
        # 글자 바깥 1~2px 테두리에서 원본 외곽선 색이 뚜렷하게 잡히면 참고
        dil1 = cv2.dilate(mask, kernel3, iterations=1)
        dil2 = cv2.dilate(mask, kernel3, iterations=2)
        ring = cv2.subtract(dil2, dil1)
        ring_diff = (ring > 0) & (diff_max > 25)
        if np.count_nonzero(ring_diff) >= 12:
            ring_bgr = np.median(orig_roi[ring_diff], axis=0)
            rb, rg, rr = int(round(ring_bgr[0])), int(round(ring_bgr[1])), int(round(ring_bgr[2]))
            r_hsv = cv2.cvtColor(np.uint8([[[rb, rg, rr]]]), cv2.COLOR_BGR2HSV)[0, 0]
            if int(r_hsv[1]) < 40:
                stroke_rgb = (255, 255, 255) if int(r_hsv[2]) >= 140 else (0, 0, 0)
            else:
                stroke_rgb = (rr, rg, rb)
            # 외곽선 색이 글자 색과 너무 비슷하면 반전 색으로 보정
            s_luma = 0.299 * stroke_rgb[0] + 0.587 * stroke_rgb[1] + 0.114 * stroke_rgb[2]
            if abs(s_luma - text_luma) < 60.0:
                stroke_rgb = (255, 255, 255) if text_luma < 140.0 else (0, 0, 0)
            stroke_hex = rgb_to_hex(stroke_rgb)
        else:
            stroke_hex = "#FFFFFF" if text_luma < 140.0 else "#000000"

    return {
        "text_color": text_hex,
        "stroke_color": stroke_hex,
        "stroke_width": stroke_w,
    }


def extract_text_angle(
    orig_bgr: np.ndarray,
    cleaned_bgr: np.ndarray,
    bbox: Sequence[int],
) -> float:
    """
    원본 이미지와 클린본의 픽셀 차이(글자 픽셀 마스크)에 `cv2.minAreaRect()`를 적용해
    텍스트 기울기 각도(시계 방향 기준 `-45.0 ~ +45.0`도, 5도 미만이면 `0.0`)를 추출합니다.
    """
    img_h, img_w = cleaned_bgr.shape[:2]
    x1 = max(0, min(img_w - 1, int(bbox[0])))
    y1 = max(0, min(img_h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(img_w, int(bbox[2])))
    y2 = max(y1 + 1, min(img_h, int(bbox[3])))

    if orig_bgr.shape[:2] != cleaned_bgr.shape[:2]:
        orig_bgr = cv2.resize(orig_bgr, (img_w, img_h), interpolation=cv2.INTER_AREA)

    orig_roi = orig_bgr[y1:y2, x1:x2]
    clean_roi = cleaned_bgr[y1:y2, x1:x2]
    if orig_roi.size == 0 or clean_roi.size == 0:
        return 0.0

    diff_max = np.max(cv2.absdiff(orig_roi, clean_roi), axis=2)
    mask = (diff_max > 28).astype(np.uint8) * 255
    if np.count_nonzero(mask) < 25:
        return 0.0

    ys, xs = np.where(mask > 0)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    (_, (rw, rh), raw_angle) = cv2.minAreaRect(pts)

    # 종횡비가 거의 정사각형이면 각도 노이즈가 크므로 0도 처리
    long_side = max(rw, rh)
    short_side = max(1.0, min(rw, rh))
    if long_side / short_side < 1.25:
        return 0.0

    # OpenCV minAreaRect 각도를 시계 방향 기준 [-45, +45]도로 정규화
    angle = float(raw_angle)
    if rw < rh:
        angle = angle - 90.0
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0

    if abs(angle) < 5.0:
        return 0.0
    return round(max(-45.0, min(45.0, angle)), 1)


# ==============================================================================
# 4방향(상·하·좌·우) 외곽 여백 컷 경계 계산 · 패딩 확장 · 좌표 동기화
# ==============================================================================
def detect_panel_bounds(
    cleaned_bgr: np.ndarray,
    margin_blocks: Sequence[Dict[str, Any]],
) -> Tuple[int, int, int, int]:
    """
    외곽 여백 문구 영역을 제외한 만화 본문(컷/그림/테두리)의 4면 경계
    `(panel_top_y, panel_bottom_y, panel_left_x, panel_right_x)`를 계산합니다.
    """
    img_h, img_w = cleaned_bgr.shape[:2]
    gray = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)

    # 여백 문구 영역은 흰색으로 마스킹해 컷 경계 계산에서 제외
    for blk in margin_blocks:
        bb = blk.get("bbox")
        if bb and len(bb) == 4:
            x1 = max(0, min(img_w, int(bb[0]) - 4))
            y1 = max(0, min(img_h, int(bb[1]) - 4))
            x2 = max(0, min(img_w, int(bb[2]) + 4))
            y2 = max(0, min(img_h, int(bb[3]) + 4))
            if x2 > x1 and y2 > y1:
                gray[y1:y2, x1:x2] = 255

    ink = gray < 235
    row_density = np.mean(ink, axis=1)
    col_density = np.mean(ink, axis=0)

    ink_rows = np.where(row_density >= 0.015)[0]
    ink_cols = np.where(col_density >= 0.015)[0]

    if ink_rows.size == 0 or ink_cols.size == 0:
        return 0, img_h, 0, img_w

    panel_top_y = int(ink_rows[0])
    panel_bottom_y = int(ink_rows[-1]) + 1
    panel_left_x = int(ink_cols[0])
    panel_right_x = int(ink_cols[-1]) + 1
    return panel_top_y, panel_bottom_y, panel_left_x, panel_right_x


def _resolve_margin_caption_font(fonts_dir: str | Path = DEFAULT_FONTS_DIR) -> str:
    """외곽 여백 문구 및 세로쓰기 전용 깔끔한 고딕(`Pretendard-SemiBold` 최우선) 폰트를 반환합니다."""
    fdir = Path(fonts_dir)
    for fname in (
        "Pretendard-SemiBold.ttf",
        "Pretendard-SemiBold.otf",
        "NotoSansKR-Medium.ttf",
        "NotoSansKR-Medium.otf",
        "NanumSquareRoundB.ttf",
    ):
        p = fdir / fname
        if p.is_file() and p.stat().st_size > 10_000:
            return str(p)
    for sys_f in (r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf"):
        if Path(sys_f).is_file():
            return sys_f
    return find_default_korean_font(fonts_dir)


# 세로쓰기 시 90도 시계방향 회전해서 그릴 가로형 기호 집합
_VERTICAL_ROTATE_CHARS = set("…‥-—―~〜～()[]{}<>「」『』【】〈〉《》")
_VERTICAL_CORNER_PUNCT = set(",.")


def _layout_vertical_columns(
    text: str,
    font_size: int,
    max_col_h: int,
) -> Tuple[List[List[Tuple[str, int]]], int]:
    """
    텍스트를 위→아래(TTB) 열 단위로 분할합니다.
    반환: (columns, max_used_height) — 각 원소는 (문자, advance_px) 리스트.
    """
    # '...' 연속 마침표는 세로쓰기에서 보기 좋게 '…'로 치환
    norm = re.sub(r"\.{3,}", "…", text.strip())
    if not norm:
        return [], 0

    step_char = max(8, int(round(font_size * 1.12)))
    step_space = max(4, int(round(font_size * 0.45)))
    step_punct = max(6, int(round(font_size * 0.58)))

    columns: List[List[Tuple[str, int]]] = []
    cur_col: List[Tuple[str, int]] = []
    cur_h = 0

    for ch in norm:
        if ch == "\n":
            if cur_col:
                columns.append(cur_col)
                cur_col = []
                cur_h = 0
            continue

        if ch == " ":
            adv = step_space
        elif ch in _VERTICAL_CORNER_PUNCT:
            adv = step_punct
        else:
            adv = step_char

        # 열 높이를 초과하면 다음 열로 이동 (단, 문장부호가 새 열 맨 위에 혼자 오지 않게 현재 열 끝에 붙임)
        if cur_col and (cur_h + adv > max_col_h) and ch not in _VERTICAL_CORNER_PUNCT and ch not in "?!…":
            # 열 끝의 불필요한 공백 제거
            while cur_col and cur_col[-1][0] == " ":
                cur_col.pop()
            if cur_col:
                columns.append(cur_col)
            cur_col = []
            cur_h = 0
            if ch == " ":
                continue

        cur_col.append((ch, adv))
        cur_h += adv

    while cur_col and cur_col[-1][0] == " ":
        cur_col.pop()
    if cur_col:
        columns.append(cur_col)

    max_used_h = max((sum(adv for _, adv in col) for col in columns), default=0)
    return columns, max_used_h


def draw_vertical_text(
    pil_img: Image.Image,
    text: str,
    box: Tuple[int, int, int, int],
    font: ImageFont.FreeTypeFont,
    font_size: int,
    text_color: Tuple[int, int, int],
    stroke_color: Optional[Tuple[int, int, int]],
    stroke_width: int,
) -> Tuple[int, int, int, int, int]:
    """
    한국어 세로쓰기(위→아래, 줄바꿈은 오른쪽→왼쪽 RTL 열)를 `pil_img` 위에 직접 렌더링합니다.
    - 띄어쓰기: `font_size * 0.45` 짧은 간격
    - 쉼표/마침표(`,`, `.`): 칸 우상단에 자연스럽게 배치
    - `…`, `-`, `~`, `(`, `)` 등 가로형 기호: 90도 시계방향 회전
    - `?`, `!`: 정방향 유지
    반환: `(drawn_x1, drawn_y1, drawn_x2, drawn_y2, num_cols)`
    """
    x1, y1, x2, y2 = box
    bw = max(16, x2 - x1)
    bh = max(24, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    max_col_h = max(font_size * 2, int(bh * 0.94))
    columns, max_used_h = _layout_vertical_columns(text, font_size, max_col_h)
    if not columns:
        return x1, y1, x2, y2, 0

    num_cols = len(columns)
    col_gap = max(font_size + 4, int(round(font_size * 1.35)))
    total_w = (num_cols - 1) * col_gap + font_size
    rightmost_cx = cx + (num_cols - 1) * col_gap / 2.0
    top_y = cy - max_used_h / 2.0

    draw = ImageDraw.Draw(pil_img)
    s_fill = stroke_color if (stroke_width > 0 and stroke_color is not None) else None

    for col_idx, col in enumerate(columns):
        col_cx = rightmost_cx - col_idx * col_gap  # 오른쪽 열 → 왼쪽 열(RTL)
        cur_y = top_y

        for ch, adv in col:
            if ch == " ":
                cur_y += adv
                continue

            cell_cy = cur_y + adv / 2.0

            if ch in _VERTICAL_ROTATE_CHARS:
                # 가로형 기호를 투명 RGBA 레이어에 그린 뒤 90도 시계방향(-90) 회전해 합성
                pad = max(8, stroke_width * 2 + 6)
                cell_sz = font_size + pad * 2
                ov = Image.new("RGBA", (cell_sz, cell_sz), (0, 0, 0, 0))
                ov_d = ImageDraw.Draw(ov)
                ov_d.text(
                    (cell_sz / 2.0, cell_sz / 2.0),
                    ch,
                    font=font,
                    fill=(*text_color, 255),
                    anchor="mm",
                    stroke_width=stroke_width,
                    stroke_fill=(*s_fill, 255) if s_fill is not None else None,
                )
                rot = ov.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)
                rw, rh = rot.size
                pil_img.paste(rot, (int(round(col_cx - rw / 2.0)), int(round(cell_cy - rh / 2.0))), rot)
            elif ch in _VERTICAL_CORNER_PUNCT:
                # 쉼표/마침표는 칸의 우상단 쪽에 살짝 붙여 자연스럽게 배치
                draw.text(
                    (col_cx + font_size * 0.28, cell_cy - font_size * 0.18),
                    ch,
                    font=font,
                    fill=text_color,
                    anchor="mm",
                    stroke_width=stroke_width,
                    stroke_fill=s_fill,
                )
            else:
                draw.text(
                    (col_cx, cell_cy),
                    ch,
                    font=font,
                    fill=text_color,
                    anchor="mm",
                    stroke_width=stroke_width,
                    stroke_fill=s_fill,
                )

            cur_y += adv

    dx1 = int(round(cx - total_w / 2.0))
    dy1 = int(round(top_y))
    dx2 = int(round(cx + total_w / 2.0))
    dy2 = int(round(top_y + max_used_h))
    return dx1, dy1, dx2, dy2, num_cols


def apply_margin_layout_and_padding(
    cleaned_image_path: str | Path,
    blocks: List[Dict[str, Any]],
    separate_margins: bool = True,
    remove_margins: bool = False,
    side_margin_layout: str = "vertical",
) -> Dict[str, Any]:
    """
    4방향(`header`, `footer`, `left`, `right`) 외곽 여백 문구 무조건 감지 · 새 흰색 띠 강제 확장 · 좌표 동기화.
    - `text_free`/`text_bubble` 구분 없이 위치·비율로 `margin_type`을 재판별합니다.
    - 감지된 방향 바깥에 새 순수 흰색 띠(`header/footer=60px`, `left/right=100px`)를 무조건 이어 붙이고,
      페이지 내 모든 박스 좌표를 `(+left_pad, +top_pad)`로 동기화한 뒤 여백 문구를 새 띠 정중앙으로 이동합니다.
    """
    cleaned_path = Path(cleaned_image_path)
    cleaned_bgr = _imread_unicode(cleaned_path)
    orig_h, orig_w = cleaned_bgr.shape[:2]

    # 1) text_free 제한 없이 위치·비율로 모든 블록의 margin_type을 확실하게 재판별
    valid_types = ("header", "footer", "left", "right")
    for b in blocks:
        bb = b.get("bbox") or b.get("typeset_box")
        if bb and len(bb) == 4:
            detected_m = classify_margin_type(bb, orig_w, orig_h)
            if detected_m is not None:
                b["margin_type"] = detected_m

    margin_blocks = [b for b in blocks if b.get("margin_type") in valid_types]

    if remove_margins:
        for b in margin_blocks:
            b["margin_removed"] = True
            print(f"[MARGIN] 감지됨: {b.get('margin_type')} | text='{b.get('translated', '')}' | 단행본 모드 식자 제외")
        return {"padded": False, "pads": (0, 0, 0, 0), "removed_count": len(margin_blocks)}

    if not separate_margins or not margin_blocks:
        return {"padded": False, "pads": (0, 0, 0, 0), "removed_count": 0}

    active_margins = [
        b for b in margin_blocks
        if str(b.get("translated", b.get("text", ""))).strip() and not b.get("ai_replaced")
    ]
    if not active_margins:
        return {"padded": False, "pads": (0, 0, 0, 0), "removed_count": 0}

    # 2) 복잡한 컷 경계 계산 없이 감지된 방향 바깥에 새 순수 흰색 띠 강제 추가
    has_header = any(b.get("margin_type") == "header" for b in active_margins)
    has_footer = any(b.get("margin_type") == "footer" for b in active_margins)
    has_left = any(b.get("margin_type") == "left" for b in active_margins)
    has_right = any(b.get("margin_type") == "right" for b in active_margins)

    top_pad = 60 if has_header else 0
    bottom_pad = 60 if has_footer else 0
    left_pad = 100 if has_left else 0
    right_pad = 100 if has_right else 0

    cleaned_bgr = cv2.copyMakeBorder(
        cleaned_bgr,
        top_pad,
        bottom_pad,
        left_pad,
        right_pad,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    _imwrite_unicode(cleaned_path, cleaned_bgr)

    # 3) 핵심: 페이지 내 모든 박스의 bbox / typeset_box 좌표를 (+left_pad, +top_pad) 일괄 시프트
    for b in blocks:
        if b.get("bbox") and len(b["bbox"]) == 4:
            bx1, by1, bx2, by2 = b["bbox"]
            b["bbox"] = [int(bx1) + left_pad, int(by1) + top_pad, int(bx2) + left_pad, int(by2) + top_pad]
        if b.get("typeset_box") and len(b["typeset_box"]) == 4:
            tx1, ty1, tx2, ty2 = b["typeset_box"]
            b["typeset_box"] = [int(tx1) + left_pad, int(ty1) + top_pad, int(tx2) + left_pad, int(ty2) + top_pad]
        if b.get("ai_crop_rect") and len(b["ai_crop_rect"]) == 4:
            ax1, ay1, ax2, ay2 = b["ai_crop_rect"]
            b["ai_crop_rect"] = [int(ax1) + left_pad, int(ay1) + top_pad, int(ax2) + left_pad, int(ay2) + top_pad]

    new_h, new_w = cleaned_bgr.shape[:2]
    side_mode = str(side_margin_layout or "vertical").strip().lower()
    is_vert_ttb = side_mode == "vertical"
    is_vert90 = side_mode == "vertical_90"
    margin_font_path = _resolve_margin_caption_font(DEFAULT_FONTS_DIR)

    # 4) 여백 문구 박스를 새로 생긴 순수 흰색 띠의 정중앙으로 강제 이동 + 작은 고딕/명조(16~20px) 지정
    for b in active_margins:
        mtype = b.get("margin_type")
        tr_text = str(b.get("translated", b.get("text", ""))).strip()
        bb = b.get("bbox") or [left_pad, top_pad, left_pad + 100, top_pad + 100]
        orig_cy = (int(bb[1]) + int(bb[3])) / 2.0
        orig_bh = max(60, int(bb[3]) - int(bb[1]))

        b["font_path"] = margin_font_path
        b["text_color"] = "#222222"
        b["stroke_color"] = None
        b["stroke_width"] = 0

        if mtype == "footer":
            b["typeset_box"] = [
                left_pad + 40,
                top_pad + orig_h + 10,
                max(left_pad + 120, left_pad + orig_w - 40),
                top_pad + orig_h + 50,
            ]
            b["margin_max_font"] = 20
            b["margin_single_line"] = True
            b["angle"] = 0.0
            b["margin_vertical_90"] = False
            print(f"[MARGIN] 감지됨: footer | text='{tr_text}' | bottom_pad={bottom_pad}px 추가 및 좌표 이동 완료")
        elif mtype == "header":
            b["typeset_box"] = [
                left_pad + 40,
                10,
                max(left_pad + 120, left_pad + orig_w - 40),
                50,
            ]
            b["margin_max_font"] = 20
            b["margin_single_line"] = True
            b["angle"] = 0.0
            b["margin_vertical_90"] = False
            print(f"[MARGIN] 감지됨: header | text='{tr_text}' | top_pad={top_pad}px 추가 및 좌표 이동 완료")
        elif mtype == "left":
            half_h = max(orig_bh * 0.75, 130.0 if (is_vert_ttb or is_vert90) else 80.0)
            zy1 = max(top_pad + 8, int(round(orig_cy - half_h)))
            zy2 = min(top_pad + orig_h - 8, int(round(orig_cy + half_h)))
            b["typeset_box"] = [8, zy1, 90, max(zy1 + 60, zy2)]
            b["margin_max_font"] = 20 if is_vert_ttb else 18
            b["margin_single_line"] = False
            b["vertical"] = is_vert_ttb
            b["angle"] = -90.0 if is_vert90 else 0.0
            b["margin_vertical_90"] = is_vert90
            print(f"[MARGIN] 감지됨: left ({side_mode}) | text='{tr_text}' | left_pad={left_pad}px 추가 및 좌표 이동 완료")
        elif mtype == "right":
            half_h = max(orig_bh * 0.75, 130.0 if (is_vert_ttb or is_vert90) else 80.0)
            zy1 = max(top_pad + 8, int(round(orig_cy - half_h)))
            zy2 = min(top_pad + orig_h - 8, int(round(orig_cy + half_h)))
            b["typeset_box"] = [left_pad + orig_w + 10, zy1, new_w - 8, max(zy1 + 60, zy2)]
            b["margin_max_font"] = 20 if is_vert_ttb else 18
            b["margin_single_line"] = False
            b["vertical"] = is_vert_ttb
            b["angle"] = 90.0 if is_vert90 else 0.0
            b["margin_vertical_90"] = is_vert90
            print(f"[MARGIN] 감지됨: right ({side_mode}) | text='{tr_text}' | right_pad={right_pad}px 추가 및 좌표 이동 완료")

    return {
        "padded": True,
        "pads": (top_pad, bottom_pad, left_pad, right_pad),
        "removed_count": 0,
    }


@dataclass
class TypesetResult:
    """3단계 한국어 식자 최종 결과."""

    cleaned_image_path: str
    final_image_bgr: np.ndarray
    output_path: Optional[str] = None
    font_path: Optional[str] = None
    rendered_count: int = 0
    block_font_sizes: Optional[Dict[int, int]] = None  # {block_id: final_font_size}
    block_styles: Optional[Dict[int, Dict[str, Any]]] = None  # {block_id: {text_color, stroke_color, stroke_width}}


# ==============================================================================
# 2-Pass 페이지 균일화 + typeset_box 기반 한국어 식자 렌더러
# ==============================================================================
class MangaTypesetter:
    """
    RT-DETR-v2 매칭 결과(`typeset_box`) 안에서 2-Pass 페이지 내 폰트 크기 균일화와
    `draw.multiline_textbbox` + `anchor="mm"` 정중앙 식자를 수행하는 클래스.
    """

    def __init__(
        self,
        font_path: Optional[str | Path] = None,
        fonts_dir: str | Path = DEFAULT_FONTS_DIR,
        min_font_size: int = 12,
        max_font_size: int = 40,
        font_scale: float = 1.0,
        uniform_font_sizing: bool = True,
        line_spacing_ratio: float = 0.15,
        stroke_width: int = 2,
        fill_limit_ratio: float = 0.94,
        enable_clean_patch: bool = True,
        save_debug_image: bool = True,
        preserve_original_color: bool = True,
        style_fonts: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        self.fonts_dir = Path(fonts_dir)
        self.font_path = str(font_path) if font_path else find_default_korean_font(fonts_dir)
        self.style_fonts = resolve_style_fonts(
            fonts_dir=fonts_dir,
            overrides=style_fonts or {"dialogue": self.font_path},
        )
        if font_path and Path(font_path).is_file() and not (style_fonts and style_fonts.get("dialogue")):
            self.style_fonts["dialogue"] = str(font_path)
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.font_scale = max(0.6, min(1.5, float(font_scale)))
        self.uniform_font_sizing = bool(uniform_font_sizing)
        self.line_spacing_ratio = line_spacing_ratio
        self.stroke_width = stroke_width
        self.fill_limit_ratio = fill_limit_ratio
        self.enable_clean_patch = enable_clean_patch
        self.save_debug_image = save_debug_image
        self.preserve_original_color = bool(preserve_original_color)
        self._font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _load_font(self, size: int, font_path: Optional[str] = None) -> ImageFont.FreeTypeFont:
        sz = max(1, int(size))
        fp = font_path if (font_path and Path(font_path).is_file()) else self.font_path
        key = (fp, sz)
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(fp, size=sz)
        return self._font_cache[key]

    def _line_spacing_px(self, font_size: int) -> int:
        return max(2, int(round(font_size * self.line_spacing_ratio)))

    @staticmethod
    def _measure_single_line_width(
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont,
        stroke_width: int,
    ) -> int:
        if not text:
            return 0
        bb = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
        return bb[2] - bb[0]

    @staticmethod
    def _measure_multiline_size(
        draw: ImageDraw.ImageDraw,
        wrapped_text: str,
        font: ImageFont.FreeTypeFont,
        spacing: int,
        stroke_width: int,
    ) -> Tuple[int, int]:
        bb = draw.multiline_textbbox(
            (0, 0),
            wrapped_text,
            font=font,
            spacing=spacing,
            align="center",
            stroke_width=stroke_width,
        )
        return bb[2] - bb[0], bb[3] - bb[1]

    # --------------------------------------------------------------------------
    # 어절(띄어쓰기) 단위 균형 줄바꿈 + 문장부호 분리 방지
    # --------------------------------------------------------------------------
    def _balance_words(
        self,
        draw: ImageDraw.ImageDraw,
        words: List[str],
        font: ImageFont.FreeTypeFont,
        max_width: int,
        stroke_width: int,
        allow_char_break: bool,
    ) -> Optional[List[str]]:
        if not words:
            return []

        checked: List[str] = []
        for word in words:
            w_px = self._measure_single_line_width(draw, word, font, stroke_width)
            if w_px <= max_width:
                checked.append(word)
            elif not allow_char_break:
                return None
            else:
                chunks: List[str] = []
                cur = ""
                for ch in word:
                    test = cur + ch
                    tw = self._measure_single_line_width(draw, test, font, stroke_width)
                    if tw <= max_width or not cur:
                        cur = test
                    else:
                        chunks.append(cur)
                        cur = ch
                if cur:
                    if chunks and _TRAILING_PUNCT_RE.match(cur):
                        chunks[-1] = chunks[-1] + cur
                    else:
                        chunks.append(cur)
                checked.extend(chunks)

        n = len(checked)
        if n == 1:
            return checked

        line_widths: Dict[Tuple[int, int], int] = {}
        for i in range(n):
            line = ""
            for j in range(i, n):
                line = f"{line} {checked[j]}" if line else checked[j]
                lw = self._measure_single_line_width(draw, line, font, stroke_width)
                if lw <= max_width or i == j:
                    line_widths[(i, j)] = lw
                else:
                    break

        INF = float("inf")
        dp = [INF] * (n + 1)
        next_idx = [n] * (n + 1)
        dp[n] = 0.0

        for i in range(n - 1, -1, -1):
            for j in range(i, n):
                if (i, j) not in line_widths:
                    break
                lw = line_widths[(i, j)]
                slack = max(0.0, float(max_width - lw))
                if j == n - 1:
                    cost = (slack * 0.45) ** 2
                    if lw < max_width * 0.28 and i > 0:
                        cost += (max_width * 0.35) ** 2
                else:
                    cost = slack ** 2

                total = cost + dp[j + 1]
                if total < dp[i]:
                    dp[i] = total
                    next_idx[i] = j + 1

        lines: List[str] = []
        idx = 0
        while idx < n:
            nxt = next_idx[idx]
            lines.append(" ".join(checked[idx:nxt]))
            idx = nxt
        return lines

    def _wrap_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont,
        max_width: int,
        stroke_width: int,
        allow_char_break: bool = False,
    ) -> Optional[List[str]]:
        all_lines: List[str] = []
        for para in text.replace("\r\n", "\n").split("\n"):
            words = _tokenize_words_keep_punct(para)
            if not words:
                continue
            wrapped = self._balance_words(
                draw=draw,
                words=words,
                font=font,
                max_width=max_width,
                stroke_width=stroke_width,
                allow_char_break=allow_char_break,
            )
            if wrapped is None:
                return None
            all_lines.extend(wrapped)
        return all_lines or [text]

    # --------------------------------------------------------------------------
    # 엄격한 multiline_textbbox 기반 최대 폰트 크기 결정
    # --------------------------------------------------------------------------
    def _fit_text_strict(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        box_w: int,
        box_h: int,
        stroke_width: int,
        max_size_override: Optional[int] = None,
        font_path: Optional[str] = None,
    ) -> Tuple[ImageFont.FreeTypeFont, str, int, int, int]:
        limit_w = max(12, int(box_w * self.fill_limit_ratio))
        limit_h = max(12, int(box_h * self.fill_limit_ratio))

        upper = max(self.min_font_size, max_size_override if max_size_override is not None else self.max_font_size)
        preferred_min = min(upper, max(15, self.min_font_size))
        hard_min = min(upper, max(9, self.min_font_size))

        def _try(size: int, allow_char_break: bool) -> Optional[Tuple[str, int, int]]:
            font = self._load_font(size, font_path=font_path)
            spacing = self._line_spacing_px(size)
            lines = self._wrap_text(draw, text, font, limit_w, stroke_width, allow_char_break)
            if lines is None:
                return None

            wrapped = "\n".join(lines)
            tw, th = self._measure_multiline_size(draw, wrapped, font, spacing, stroke_width)
            if tw <= limit_w and th <= limit_h:
                return wrapped, spacing, len(lines)
            return None

        # 1차: 어절 단위 줄바꿈 최우선 (upper -> preferred_min)
        for size in range(upper, preferred_min - 1, -1):
            res = _try(size, allow_char_break=False)
            if res is not None:
                wrapped, spacing, n_lines = res
                return self._load_font(size, font_path=font_path), wrapped, size, spacing, n_lines

        # 2차: 긴 단일 어절 대응 (upper -> preferred_min에서 글자 분할 허용)
        for size in range(upper, preferred_min - 1, -1):
            res = _try(size, allow_char_break=True)
            if res is not None:
                wrapped, spacing, n_lines = res
                return self._load_font(size, font_path=font_path), wrapped, size, spacing, n_lines

        # 3차: 아주 좁은 박스에서도 테두리를 넘지 않도록 hard_min까지 축소
        for size in range(preferred_min - 1, hard_min - 1, -1):
            res = _try(size, allow_char_break=False) or _try(size, allow_char_break=True)
            if res is not None:
                wrapped, spacing, n_lines = res
                return self._load_font(size, font_path=font_path), wrapped, size, spacing, n_lines

        font = self._load_font(hard_min, font_path=font_path)
        spacing = self._line_spacing_px(hard_min)
        lines = self._wrap_text(draw, text, font, limit_w, stroke_width, allow_char_break=True) or [text]
        return font, "\n".join(lines), hard_min, spacing, len(lines)

    # --------------------------------------------------------------------------
    # 밝은 말풍선 Clean Patch & 글자/외곽선 색상 판별
    # --------------------------------------------------------------------------
    @staticmethod
    def _analyze_patch_and_colors(
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        is_text_free: bool,
    ) -> Tuple[bool, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], bool]:
        """
        Returns: (use_patch, patch_rgb, text_color, stroke_color, needs_heavy_stroke)
        """
        x1, y1, x2, y2 = bbox
        roi = image_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return False, (255, 255, 255), (15, 15, 15), (255, 255, 255), True

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))

        if is_text_free:
            # 배경이 밝은 흰색(평균 밝기 > 210)이면 일반 대사처럼 깔끔하게 검은 글씨(외곽선 없음)로 식자
            if mean_luma > 210.0:
                return False, (255, 255, 255), (15, 15, 15), (255, 255, 255), False
            # 어둡거나 톤/그림이 깔린 배경이면 검은 글씨 + 흰색 외곽선(stroke)으로 가독성 확보
            return False, (255, 255, 255), (15, 15, 15), (255, 255, 255), True

        if mean_luma >= 210.0 and std_luma <= 28.0:
            median_bgr = np.median(roi.reshape(-1, 3), axis=0)
            patch_rgb = (int(median_bgr[2]), int(median_bgr[1]), int(median_bgr[0]))
            return True, patch_rgb, (15, 15, 15), patch_rgb, False

        if mean_luma < 120.0:
            return False, (0, 0, 0), (255, 255, 255), (15, 15, 15), True

        return False, (255, 255, 255), (15, 15, 15), (255, 255, 255), True

    def render(
        self,
        cleaned_image_path: str | Path,
        blocks: Sequence[TranslatedBlock | Dict[str, Any]],
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
        original_image_path: Optional[str | Path] = None,
        preserve_original_color: Optional[bool] = None,
    ) -> TypesetResult:
        """
        2-Pass 페이지 내 폰트 크기 균일화 및 원본 글자 색상 자동 유지를 적용해
        클린본 이미지 위에 한국어 대사를 식자합니다.
        """
        cleaned_path = Path(cleaned_image_path)
        image_bgr = _imread_unicode(cleaned_path)
        img_h, img_w = image_bgr.shape[:2]

        use_orig_color = self.preserve_original_color if preserve_original_color is None else bool(preserve_original_color)
        orig_bgr: Optional[np.ndarray] = None
        if use_orig_color and original_image_path and Path(original_image_path).is_file():
            try:
                orig_bgr = _imread_unicode(original_image_path)
            except Exception:
                orig_bgr = None

        pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # ------------------------------------------------------------------
        # Pass 1: 모든 유효 블록의 최대 가능 폰트 크기(raw_size) 사전 계산
        # ------------------------------------------------------------------
        prepared: List[Dict[str, Any]] = []
        bubble_raw_sizes: List[int] = []

        # 전체 배율(font_scale > 1.0)이 커졌을 때를 고려해 1단계 탐색 상한을 여유 있게 설정
        pass1_upper = max(self.min_font_size, int(round(self.max_font_size * max(1.0, self.font_scale))))

        for loop_idx, blk in enumerate(blocks, start=1):
            if isinstance(blk, TranslatedBlock):
                blk_id = blk.id
                text = blk.translated.strip()
                orig_bbox = blk.bbox
                ts_bbox = blk.typeset_box or blk.bbox
                label = blk.label
                style_tag = getattr(blk, "style", "dialogue") or "dialogue"
                manual_font_size = 0
                manual_override = False
                ai_replaced = False
                custom_font_path = None
                manual_angle = None
            else:
                blk_id = int(blk.get("id", loop_idx))
                text = str(blk.get("translated", blk.get("text", ""))).strip()
                orig_bbox = blk.get("bbox")
                ts_bbox = blk.get("typeset_box") or orig_bbox
                label = str(blk.get("label", LABEL_TEXT_BUBBLE))
                style_tag = str(blk.get("style") or "dialogue").strip().lower()
                if style_tag not in ("dialogue", "shout", "sfx_heavy", "sfx_soft", "title"):
                    style_tag = "dialogue"
                manual_override = bool(blk.get("manual_override", False))
                ai_replaced = bool(blk.get("ai_replaced", False))
                custom_font_path = blk.get("font_path")
                manual_angle = blk.get("angle")
                try:
                    manual_font_size = int(blk.get("font_size") or 0)
                except (ValueError, TypeError):
                    manual_font_size = 0

            # AI 이미지 편집으로 이미 클린본 위에 직접 교체된 박스 또는 단행본 모드 제외 여백 문구는 건너뜀!
            if ai_replaced:
                print(f"[{blk_id:02d}] ({label}/{style_tag}) AI 이미지 교체 완료 상태 → Pillow 식자 건너뜀")
                continue
            if isinstance(blk, dict) and blk.get("margin_removed"):
                print(f"[{blk_id:02d}] ({label}/margin={blk.get('margin_type')}) 단행본 모드 여백 문구 제외")
                continue

            # 번역문을 비워둔 블록은 식자 제외!
            if not text or not ts_bbox or len(ts_bbox) != 4:
                continue

            # 개별 박스 폰트 오버라이드 > 스타일별 폰트 > 기본 폰트
            if custom_font_path and Path(str(custom_font_path)).is_file():
                block_font_path = str(custom_font_path)
            else:
                block_font_path = self.style_fonts.get(style_tag, self.font_path)

            text = _sanitize_manga_text(text)
            if not text:
                continue

            # 렌더링 직전 폰트 글리프(cmap) 검사: 미지원 특수기호 제거 + 한글 미지원 시 표준 폰트 폴백
            filtered_text, needs_hangul_fallback = filter_unsupported_glyphs(text, block_font_path)
            if needs_hangul_fallback:
                fb_font = _resolve_hangul_fallback_font(self.fonts_dir)
                print(
                    f"[FONT FALLBACK] id={blk_id}: '{Path(block_font_path).name}' 한글 음절 미지원 → "
                    f"'{Path(fb_font).name}'으로 폴백"
                )
                block_font_path = fb_font
                filtered_text, _ = filter_unsupported_glyphs(text, block_font_path)
            text = filtered_text
            if not text:
                continue

            is_text_free = label == LABEL_TEXT_FREE

            x1 = max(0, int(ts_bbox[0]))
            y1 = max(0, int(ts_bbox[1]))
            x2 = min(img_w, int(ts_bbox[2]))
            y2 = min(img_h, int(ts_bbox[3]))
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)

            use_patch, patch_rgb, text_color, stroke_color, needs_heavy_stroke = self._analyze_patch_and_colors(
                image_bgr, (x1, y1, x2, y2), is_text_free=is_text_free
            )
            if is_text_free and not needs_heavy_stroke:
                active_stroke = 0
            elif self.enable_clean_patch and use_patch:
                active_stroke = 1
            else:
                active_stroke = max(2, self.stroke_width)

            # 원본 글자 색상 자동 추출 또는 편집기 수동 색상 오버라이드 적용
            blk_dict = blk if isinstance(blk, dict) else {}
            manual_tc_hex = blk_dict.get("text_color")
            manual_sc_hex = blk_dict.get("stroke_color")
            manual_sw = blk_dict.get("stroke_width")

            if manual_override and manual_tc_hex and hex_to_rgb(manual_tc_hex):
                text_color = hex_to_rgb(manual_tc_hex)  # type: ignore[assignment]
                if manual_sc_hex and hex_to_rgb(manual_sc_hex):
                    stroke_color = hex_to_rgb(manual_sc_hex)  # type: ignore[assignment]
                    active_stroke = int(manual_sw) if manual_sw is not None else max(2, self.stroke_width)
                elif manual_sw is not None and int(manual_sw) == 0:
                    active_stroke = 0
            elif use_orig_color:
                if manual_tc_hex and hex_to_rgb(manual_tc_hex):
                    text_color = hex_to_rgb(manual_tc_hex)  # type: ignore[assignment]
                    if manual_sc_hex and hex_to_rgb(manual_sc_hex):
                        stroke_color = hex_to_rgb(manual_sc_hex)  # type: ignore[assignment]
                        active_stroke = int(manual_sw) if manual_sw is not None else max(2, self.stroke_width)
                    elif manual_sw is not None:
                        active_stroke = int(manual_sw)
                elif orig_bgr is not None and orig_bbox and len(orig_bbox) == 4:
                    extracted = extract_text_color_and_stroke(
                        orig_bgr=orig_bgr,
                        cleaned_bgr=image_bgr,
                        bbox=orig_bbox,
                        is_text_free=is_text_free,
                        default_stroke_width=self.stroke_width,
                    )
                    ext_tc = hex_to_rgb(extracted["text_color"])
                    if ext_tc is not None:
                        text_color = ext_tc
                    if extracted["stroke_color"] and hex_to_rgb(extracted["stroke_color"]):
                        stroke_color = hex_to_rgb(extracted["stroke_color"])  # type: ignore[assignment]
                        active_stroke = int(extracted["stroke_width"])
                    else:
                        active_stroke = 0

            # shout / sfx_heavy 스타일은 임팩트 있는 두꺼운 외곽선 보강
            if style_tag in ("shout", "sfx_heavy") and active_stroke < 3 and not (manual_override and manual_sw is not None):
                active_stroke = 3
                if stroke_color == text_color:
                    t_luma = 0.299 * text_color[0] + 0.587 * text_color[1] + 0.114 * text_color[2]
                    stroke_color = (255, 255, 255) if t_luma < 140 else (0, 0, 0)

            # 회전 각도 결정: 수동 지정 값 > sfx_heavy/sfx_soft/title 자동 추출 > 0도
            # (좌·우 여백 90도 세로 회전 지원 위해 -90 ~ +90 범위 허용)
            if manual_angle is not None:
                try:
                    angle_deg = max(-90.0, min(90.0, float(manual_angle)))
                except (ValueError, TypeError):
                    angle_deg = 0.0
            elif style_tag in ("sfx_heavy", "sfx_soft", "title") and orig_bgr is not None and orig_bbox and len(orig_bbox) == 4:
                angle_deg = extract_text_angle(orig_bgr, image_bgr, orig_bbox)
            else:
                angle_deg = 0.0

            is_margin_vert90 = bool(blk_dict.get("margin_vertical_90", False)) or abs(abs(angle_deg) - 90.0) < 1.0
            margin_max_font = int(blk_dict.get("margin_max_font") or 0)
            fit_w, fit_h = (bh, bw) if is_margin_vert90 else (bw, bh)

            # 스타일 메타데이터(Hex + 스타일/폰트/각도) 저장용
            style_meta = {
                "style": style_tag,
                "font_path": block_font_path,
                "angle": round(angle_deg, 1),
                "text_color": rgb_to_hex(text_color),
                "stroke_color": rgb_to_hex(stroke_color) if active_stroke > 0 else None,
                "stroke_width": int(active_stroke),
                "ai_replaced": False,
            }

            is_margin_block = bool(blk_dict.get("margin_type"))
            is_margin_single_line = bool(blk_dict.get("margin_single_line", False))
            is_vertical = bool(blk_dict.get("vertical", False))
            style_meta["vertical"] = is_vertical
            if is_margin_block:
                use_patch = False
            if (is_vertical or is_margin_block) and not (custom_font_path and Path(str(custom_font_path)).is_file()):
                block_font_path = _resolve_margin_caption_font(self.fonts_dir)
                style_meta["font_path"] = block_font_path
            if is_vertical and text_color in ((0, 0, 0), (15, 15, 15), (17, 17, 17)):
                text_color = (34, 34, 34)  # #222222 눈이 편한 진한 먹색
                style_meta["text_color"] = "#222222"

            # 마우스 인터랙티브 편집기에서 사용자가 직접 맞춘 박스/폰트 크기는 100% 그대로 존중!
            if is_vertical:
                if manual_override and manual_font_size > 0:
                    raw_size = manual_font_size
                else:
                    max_v_sz = margin_max_font if margin_max_font > 0 else (manual_font_size if manual_font_size > 0 else 20)
                    max_v_sz = min(max_v_sz, 24) if is_margin_block else min(max_v_sz, pass1_upper)
                    min_v_sz = 13 if is_margin_block else max(12, self.min_font_size)
                    raw_size = min_v_sz
                    for sz in range(max_v_sz, min_v_sz - 1, -1):
                        cols_v, max_h_v = _layout_vertical_columns(text, sz, max(sz * 2, int(bh * 0.94)))
                        n_cols_v = max(1, len(cols_v))
                        col_gap_v = max(sz + 4, int(round(sz * 1.35)))
                        tot_w_v = (n_cols_v - 1) * col_gap_v + sz
                        if tot_w_v <= int(bw * 0.94) and max_h_v <= int(bh * 0.96) and (not is_margin_block or n_cols_v <= 3):
                            raw_size = sz
                            break
                font = self._load_font(raw_size, font_path=block_font_path)
                spacing = 2
                wrapped_text = text
                cols_final, _ = _layout_vertical_columns(text, raw_size, max(raw_size * 2, int(bh * 0.94)))
                line_count = max(1, len(cols_final))
            elif manual_override and manual_font_size > 0:
                font = self._load_font(manual_font_size, font_path=block_font_path)
                spacing = self._line_spacing_px(manual_font_size)
                lines = self._wrap_text(
                    draw, text, font, max(12, fit_w), active_stroke, allow_char_break=False
                ) or self._wrap_text(
                    draw, text, font, max(12, fit_w), active_stroke, allow_char_break=True
                ) or [text]
                wrapped_text = "\n".join(lines)
                raw_size = manual_font_size
                line_count = len(lines)
            elif is_margin_single_line:
                # 상·하단 여백 문구: 20px부터 축소해 1줄에 깔끔하게 들어가도록 우선 맞춤
                fitted_single = None
                max_m_sz = margin_max_font if margin_max_font > 0 else 20
                for sz in range(max_m_sz, 10, -1):
                    f_cand = self._load_font(sz, font_path=block_font_path)
                    tw_s, th_s = self._measure_multiline_size(draw, text, f_cand, 2, active_stroke)
                    if tw_s <= int(fit_w * 0.96) and th_s <= int(fit_h * 0.92):
                        fitted_single = (f_cand, text, sz, 2, 1)
                        break
                if fitted_single is not None:
                    font, wrapped_text, raw_size, spacing, line_count = fitted_single
                else:
                    font, wrapped_text, raw_size, spacing, line_count = self._fit_text_strict(
                        draw=draw,
                        text=text,
                        box_w=fit_w,
                        box_h=fit_h,
                        stroke_width=active_stroke,
                        max_size_override=max_m_sz,
                        font_path=block_font_path,
                    )
            else:
                upper_for_block = manual_font_size if manual_font_size > 0 else pass1_upper
                if margin_max_font > 0:
                    upper_for_block = min(upper_for_block, margin_max_font)
                font, wrapped_text, raw_size, spacing, line_count = self._fit_text_strict(
                    draw=draw,
                    text=text,
                    box_w=fit_w,
                    box_h=fit_h,
                    stroke_width=active_stroke,
                    max_size_override=upper_for_block,
                    font_path=block_font_path,
                )

            if label == LABEL_TEXT_BUBBLE and style_tag == "dialogue" and not is_margin_block and manual_font_size <= 0 and not manual_override:
                bubble_raw_sizes.append(raw_size)

            prepared.append(
                {
                    "id": blk_id,
                    "text": text,
                    "label": label,
                    "margin_type": blk_dict.get("margin_type"),
                    "vertical": is_vertical,
                    "style": style_tag,
                    "font_path": block_font_path,
                    "angle": angle_deg,
                    "orig_bbox": orig_bbox,
                    "box": (x1, y1, x2, y2),
                    "bw": fit_w,
                    "bh": fit_h,
                    "use_patch": use_patch and not (manual_override and not str(blk.get("original", "") if isinstance(blk, dict) else "").strip()),
                    "patch_rgb": patch_rgb,
                    "text_color": text_color,
                    "stroke_color": stroke_color,
                    "active_stroke": active_stroke,
                    "style_meta": style_meta,
                    "manual_font_size": manual_font_size,
                    "manual_override": manual_override,
                    "raw_size": raw_size,
                    "font": font,
                    "wrapped_text": wrapped_text,
                    "spacing": spacing,
                    "line_count": line_count,
                }
            )

        # ------------------------------------------------------------------
        # Pass 2: 페이지 내 일반 대사 중앙값(Median) 기준 균일화 클램핑 [0.85 ~ 1.15]
        # ------------------------------------------------------------------
        if self.uniform_font_sizing and bubble_raw_sizes:
            median_raw = float(np.median(bubble_raw_sizes))
            base_size = median_raw * self.font_scale
            clamp_min = max(self.min_font_size, int(round(base_size * 0.85)))
            clamp_max = max(clamp_min, int(round(base_size * 1.15)))
            print(
                f"[Typeset 2-Pass] 페이지 기준 크기(base_size)={base_size:.1f}px "
                f"(median={median_raw:.1f}px × scale={self.font_scale:.2f}) | "
                f"균일화 범위=[{clamp_min}px ~ {clamp_max}px]"
            )
        else:
            clamp_min = self.min_font_size
            clamp_max = int(round(self.max_font_size * self.font_scale))

        rendered_count = 0
        block_font_sizes: Dict[int, int] = {}
        block_styles: Dict[int, Dict[str, Any]] = {}
        debug_items: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int, int, int], int]] = []
        gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # ------------------------------------------------------------------
        # Pass 2A: 최종 렌더링 계획 수립 & 정면 충돌 중복 스킵 / 미세 겹침 해소
        # ------------------------------------------------------------------
        def _calc_plan_bb(plan: Dict[str, Any]) -> Tuple[float, float, float, float]:
            p_cx, p_cy = plan["cx"], plan["cy"]
            if plan["item"].get("vertical"):
                p_fsz = plan["font_size"]
                p_bh = plan["bh"]
                cols_e, max_h_e = _layout_vertical_columns(plan["text"], p_fsz, max(p_fsz * 2, int(p_bh * 0.94)))
                n_c = max(1, len(cols_e))
                c_gap = max(p_fsz + 4, int(round(p_fsz * 1.35)))
                tot_w = (n_c - 1) * c_gap + p_fsz
                return (p_cx - tot_w / 2.0, p_cy - max_h_e / 2.0, p_cx + tot_w / 2.0, p_cy + max_h_e / 2.0)
            bb_e = draw.multiline_textbbox(
                (p_cx, p_cy),
                plan["wrapped_text"],
                font=plan["font"],
                anchor="mm",
                spacing=plan["spacing"],
                align="center",
                stroke_width=plan["active_stroke"],
            )
            return (float(bb_e[0]), float(bb_e[1]), float(bb_e[2]), float(bb_e[3]))

        def _is_clear_of_dark_border(bb: Tuple[float, float, float, float]) -> bool:
            bx1 = max(0, int(round(bb[0])))
            by1 = max(0, int(round(bb[1])))
            bx2 = min(img_w, int(round(bb[2])))
            by2 = min(img_h, int(round(bb[3])))
            if bx2 <= bx1 or by2 <= by1:
                return False
            roi_g = gray_full[by1:by2, bx1:bx2]
            return float(np.mean(roi_g < 120)) < 0.03

        def _shrink_plan_by_1px(plan: Dict[str, Any]) -> bool:
            cur_fsz = plan["font_size"]
            min_allowed = max(10, self.min_font_size)
            if cur_fsz <= min_allowed:
                return False
            new_fsz = cur_fsz - 1
            if plan["item"].get("vertical"):
                plan["font_size"] = new_fsz
                plan["font"] = self._load_font(new_fsz, font_path=plan["item"]["font_path"])
                plan["bb"] = _calc_plan_bb(plan)
                return True
            f_new, w_new, sz_new, sp_new, ln_new = self._fit_text_strict(
                draw=draw,
                text=plan["text"],
                box_w=plan["bw"],
                box_h=plan["bh"],
                stroke_width=plan["active_stroke"],
                max_size_override=new_fsz,
                font_path=plan["item"]["font_path"],
            )
            if sz_new >= cur_fsz:
                return False
            plan["font"] = f_new
            plan["wrapped_text"] = w_new
            plan["font_size"] = sz_new
            plan["spacing"] = sp_new
            plan["line_count"] = ln_new
            plan["bb"] = _calc_plan_bb(plan)
            return True

        plans: List[Dict[str, Any]] = []
        for item in prepared:
            blk_id = item["id"]
            text = item["text"]
            label = item["label"]
            x1, y1, x2, y2 = item["box"]
            bw, bh = item["bw"], item["bh"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            active_stroke = item["active_stroke"]
            raw_size = item["raw_size"]

            if item.get("vertical") or item.get("margin_type"):
                target_cap = raw_size
            elif item.get("manual_override") and item["manual_font_size"] > 0:
                target_cap = raw_size
            elif item["manual_font_size"] > 0:
                target_cap = min(raw_size, item["manual_font_size"])
            elif label == LABEL_TEXT_BUBBLE and self.uniform_font_sizing and bubble_raw_sizes:
                scaled_desired = int(round(raw_size * self.font_scale))
                clamped = max(clamp_min, min(clamp_max, scaled_desired))
                target_cap = min(raw_size, clamped)
            else:
                target_cap = min(raw_size, max(self.min_font_size, int(round(raw_size * self.font_scale))))

            if target_cap != raw_size:
                font, wrapped_text, font_size, spacing, line_count = self._fit_text_strict(
                    draw=draw,
                    text=text,
                    box_w=bw,
                    box_h=bh,
                    stroke_width=active_stroke,
                    max_size_override=target_cap,
                    font_path=item["font_path"],
                )
            else:
                font = item["font"]
                wrapped_text = item["wrapped_text"]
                font_size = raw_size
                spacing = item["spacing"]
                line_count = item["line_count"]

            plan = {
                "item": item,
                "id": blk_id,
                "text": text,
                "label": label,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "bw": bw, "bh": bh,
                "cx": cx, "cy": cy,
                "active_stroke": active_stroke,
                "raw_size": raw_size,
                "font": font,
                "wrapped_text": wrapped_text,
                "font_size": font_size,
                "spacing": spacing,
                "line_count": line_count,
                "skip": False,
            }
            plan["bb"] = _calc_plan_bb(plan)
            plans.append(plan)

        # 렌더링 직전 충돌 검사:
        # 1) 정면 충돌(작은 쪽 면적 기준 40% 이상 겹침) + 텍스트 유사도 >= 0.5 -> 밀어내지 않고 후순위 블록 즉시 스킵
        # 2) 서로 다른 정상 대사끼리 끝부분만 살짝 겹침 -> 반대 방향 2px 미세 이동 + 폰트 1px 축소로 간격 확보
        SAFETY_MARGIN = 4.0
        for i in range(len(plans)):
            if plans[i]["skip"] or plans[i]["item"].get("manual_override"):
                continue
            for j in range(i + 1, len(plans)):
                if plans[j]["skip"] or plans[j]["item"].get("manual_override"):
                    continue
                pi, pj = plans[i], plans[j]

                ios_raw = _bbox_ios(pi["bb"], pj["bb"])
                sim_txt = _text_similarity(pi["text"], pj["text"])
                if ios_raw >= 0.40 and sim_txt >= 0.50:
                    print(
                        f"[Typeset 중복 스킵] id={pj['id']} ('{pj['text']}') vs id={pi['id']} ('{pi['text']}') | "
                        f"overlap={ios_raw * 100:.0f}%, sim={sim_txt:.2f}",
                        flush=True,
                    )
                    pj["skip"] = True
                    continue

                had_collision = False
                for _step in range(30):
                    a = (pi["bb"][0] - SAFETY_MARGIN, pi["bb"][1] - SAFETY_MARGIN, pi["bb"][2] + SAFETY_MARGIN, pi["bb"][3] + SAFETY_MARGIN)
                    b = (pj["bb"][0] - SAFETY_MARGIN, pj["bb"][1] - SAFETY_MARGIN, pj["bb"][2] + SAFETY_MARGIN, pj["bb"][3] + SAFETY_MARGIN)
                    ov_x = min(a[2], b[2]) - max(a[0], b[0])
                    ov_y = min(a[3], b[3]) - max(a[1], b[1])
                    if ov_x <= 0.0 or ov_y <= 0.0:
                        break
                    had_collision = True

                    moved = False
                    if ov_x <= ov_y:
                        dir_i = -2.0 if pi["cx"] <= pj["cx"] else 2.0
                        dir_j = -dir_i
                        cand_i = (pi["bb"][0] + dir_i, pi["bb"][1], pi["bb"][2] + dir_i, pi["bb"][3])
                        cand_j = (pj["bb"][0] + dir_j, pj["bb"][1], pj["bb"][2] + dir_j, pj["bb"][3])
                        if _is_clear_of_dark_border(cand_i):
                            pi["cx"] += dir_i
                            pi["bb"] = cand_i
                            moved = True
                        if _is_clear_of_dark_border(cand_j):
                            pj["cx"] += dir_j
                            pj["bb"] = cand_j
                            moved = True
                    else:
                        dir_i = -2.0 if pi["cy"] <= pj["cy"] else 2.0
                        dir_j = -dir_i
                        cand_i = (pi["bb"][0], pi["bb"][1] + dir_i, pi["bb"][2], pi["bb"][3] + dir_i)
                        cand_j = (pj["bb"][0], pj["bb"][1] + dir_j, pj["bb"][2], pj["bb"][3] + dir_j)
                        if _is_clear_of_dark_border(cand_i):
                            pi["cy"] += dir_i
                            pi["bb"] = cand_i
                            moved = True
                        if _is_clear_of_dark_border(cand_j):
                            pj["cy"] += dir_j
                            pj["bb"] = cand_j
                            moved = True

                    a2 = (pi["bb"][0] - SAFETY_MARGIN, pi["bb"][1] - SAFETY_MARGIN, pi["bb"][2] + SAFETY_MARGIN, pi["bb"][3] + SAFETY_MARGIN)
                    b2 = (pj["bb"][0] - SAFETY_MARGIN, pj["bb"][1] - SAFETY_MARGIN, pj["bb"][2] + SAFETY_MARGIN, pj["bb"][3] + SAFETY_MARGIN)
                    if min(a2[2], b2[2]) - max(a2[0], b2[0]) > 0.0 and min(a2[3], b2[3]) - max(a2[1], b2[1]) > 0.0:
                        shrunk = False
                        if pi["font_size"] >= pj["font_size"]:
                            shrunk = _shrink_plan_by_1px(pi) or _shrink_plan_by_1px(pj)
                        else:
                            shrunk = _shrink_plan_by_1px(pj) or _shrink_plan_by_1px(pi)
                        if not moved and not shrunk:
                            break

                if had_collision:
                    print(
                        f"[Typeset 미세충돌 해소] id={pi['id']}({pi['font_size']}px) <-> id={pj['id']}({pj['font_size']}px)",
                        flush=True,
                    )

        # ------------------------------------------------------------------
        # Pass 2B: 충돌 해소 완료된 블록 실제 렌더링
        # ------------------------------------------------------------------
        for plan in plans:
            if plan["skip"]:
                continue
            item = plan["item"]
            blk_id = plan["id"]
            text = plan["text"]
            label = plan["label"]
            x1, y1, x2, y2 = plan["x1"], plan["y1"], plan["x2"], plan["y2"]
            bw, bh = plan["bw"], plan["bh"]
            cx, cy = plan["cx"], plan["cy"]
            active_stroke = plan["active_stroke"]
            raw_size = plan["raw_size"]
            font = plan["font"]
            wrapped_text = plan["wrapped_text"]
            font_size = plan["font_size"]
            spacing = plan["spacing"]
            line_count = plan["line_count"]

            # 밝은 말풍선 Clean Patch 적용
            orig_bbox = item["orig_bbox"]
            if self.enable_clean_patch and item["use_patch"] and orig_bbox and len(orig_bbox) == 4:
                ox1 = max(0, int(orig_bbox[0]))
                oy1 = max(0, int(orig_bbox[1]))
                ox2 = min(img_w, int(orig_bbox[2]))
                oy2 = min(img_h, int(orig_bbox[3]))
                radius = max(4, int(min(max(1, ox2 - ox1), max(1, oy2 - oy1)) * 0.22))
                draw.rounded_rectangle([ox1, oy1, ox2, oy2], radius=radius, fill=item["patch_rgb"])

            if item.get("vertical"):
                dx1, dy1, dx2, dy2, n_cols = draw_vertical_text(
                    pil_img=pil_img,
                    text=text,
                    box=(x1, y1, x2, y2),
                    font=font,
                    font_size=font_size,
                    text_color=item["text_color"],
                    stroke_color=item["stroke_color"] if active_stroke > 0 else None,
                    stroke_width=active_stroke,
                )
                drawn_bb = (dx1, dy1, dx2, dy2)
                line_count = n_cols
            else:
                drawn_bb = draw.multiline_textbbox(
                    (cx, cy),
                    wrapped_text,
                    font=font,
                    anchor="mm",
                    spacing=spacing,
                    align="center",
                    stroke_width=active_stroke,
                )
                angle_deg = float(item.get("angle", 0.0))
                is_shadow_style = item.get("style") == "sfx_heavy"

                if abs(angle_deg) >= 0.5 or is_shadow_style:
                    # 투명 RGBA 레이어에 텍스트(+외곽선/그림자)를 그린 뒤 회전해 중심 좌표에 합성
                    raw_w = max(8, int(round(drawn_bb[2] - drawn_bb[0])))
                    raw_h = max(8, int(round(drawn_bb[3] - drawn_bb[1])))
                    pad = max(16, active_stroke * 4 + 12)
                    ov_w, ov_h = raw_w + pad * 2, raw_h + pad * 2
                    overlay = Image.new("RGBA", (ov_w, ov_h), (0, 0, 0, 0))
                    ov_draw = ImageDraw.Draw(overlay)
                    ov_cx, ov_cy = ov_w / 2.0, ov_h / 2.0

                    if is_shadow_style:
                        ov_draw.multiline_text(
                            (ov_cx + 3, ov_cy + 3),
                            wrapped_text,
                            font=font,
                            fill=(0, 0, 0, 145),
                            anchor="mm",
                            spacing=spacing,
                            align="center",
                            stroke_width=active_stroke,
                            stroke_fill=(0, 0, 0, 145) if active_stroke > 0 else None,
                        )

                    tc_rgba = (*item["text_color"], 255)
                    sc_rgba = (*item["stroke_color"], 255) if active_stroke > 0 else None
                    ov_draw.multiline_text(
                        (ov_cx, ov_cy),
                        wrapped_text,
                        font=font,
                        fill=tc_rgba,
                        anchor="mm",
                        spacing=spacing,
                        align="center",
                        stroke_width=active_stroke,
                        stroke_fill=sc_rgba,
                    )
                    if abs(angle_deg) >= 0.5:
                        # PIL rotate는 반시계 방향이 양수이므로 CSS 시계 방향과 맞추기 위해 -angle_deg 적용
                        overlay = overlay.rotate(-angle_deg, expand=True, resample=Image.Resampling.BICUBIC)
                    rw_ov, rh_ov = overlay.size
                    paste_x = int(round(cx - rw_ov / 2.0))
                    paste_y = int(round(cy - rh_ov / 2.0))
                    pil_img.paste(overlay, (paste_x, paste_y), overlay)
                else:
                    draw.multiline_text(
                        (cx, cy),
                        wrapped_text,
                        font=font,
                        fill=item["text_color"],
                        anchor="mm",
                        spacing=spacing,
                        align="center",
                        stroke_width=active_stroke,
                        stroke_fill=item["stroke_color"] if active_stroke > 0 else None,
                    )

            drawn_w = int(round(drawn_bb[2] - drawn_bb[0]))
            drawn_h = int(round(drawn_bb[3] - drawn_bb[1]))
            dir_tag = "세로쓰기" if item.get("vertical") else f"ang={float(item.get('angle', 0.0)):+.1f}°"
            print(
                f"[{blk_id:02d}] ({label}/{item['style']}, {dir_tag}) {text} | "
                f"typeset_box ({bw}x{bh}) | raw={raw_size}px -> final={font_size}px | "
                f"drawn ({drawn_w}x{drawn_h}) | lines/cols={line_count}"
            )
            block_font_sizes[blk_id] = font_size
            block_styles[blk_id] = item["style_meta"]
            debug_items.append(
                (
                    blk_id,
                    (x1, y1, x2, y2),
                    (int(round(drawn_bb[0])), int(round(drawn_bb[1])), int(round(drawn_bb[2])), int(round(drawn_bb[3]))),
                    font_size,
                )
            )
            rendered_count += 1

        final_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        saved_path: Optional[str] = None
        if save_output:
            target_path = Path(output_path) if output_path else (DEFAULT_OUTPUTS_DIR / "final_translated.png")
            _imwrite_unicode(target_path, final_bgr)
            saved_path = str(target_path)

            if self.save_debug_image:
                debug_bgr = final_bgr.copy()
                red = (0, 0, 255)
                green = (0, 210, 0)
                for blk_id, (rx1, ry1, rx2, ry2), (gx1, gy1, gx2, gy2), fsz in debug_items:
                    cv2.rectangle(debug_bgr, (rx1, ry1), (rx2, ry2), red, 2)
                    cv2.rectangle(debug_bgr, (gx1, gy1), (gx2, gy2), green, 2)
                    cv2.putText(
                        debug_bgr,
                        f"#{blk_id} ({fsz}px)",
                        (rx1 + 2, max(16, ry1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        red,
                        2,
                        cv2.LINE_AA,
                    )
                debug_path = target_path.parent / "debug_typeset.png"
                _imwrite_unicode(debug_path, debug_bgr)
                root_debug = DEFAULT_OUTPUTS_DIR / "debug_typeset.png"
                if debug_path.resolve() != root_debug.resolve():
                    _imwrite_unicode(root_debug, debug_bgr)

        return TypesetResult(
            cleaned_image_path=str(cleaned_path),
            final_image_bgr=final_bgr,
            output_path=saved_path,
            font_path=self.font_path,
            rendered_count=rendered_count,
            block_font_sizes=block_font_sizes,
            block_styles=block_styles,
        )

    def render_from_translation_result(
        self,
        cleaned_image_path: str | Path,
        translation_result: TranslationResult,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TypesetResult:
        return self.render(
            cleaned_image_path=cleaned_image_path,
            blocks=translation_result.blocks,
            output_path=output_path,
            save_output=save_output,
        )

    def render_from_json(
        self,
        cleaned_image_path: str | Path = DEFAULT_OUTPUTS_DIR / "cleaned.png",
        translated_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "translated_result.json",
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TypesetResult:
        json_path = Path(translated_json_path)
        if not json_path.exists():
            raise FileNotFoundError(
                f"2단계 번역 결과 파일이 없습니다: {json_path}\n"
                "먼저 `python modules/translate_module.py`를 실행해 주세요."
            )

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        blocks = data.get("translations", data.get("blocks", []))
        return self.render(
            cleaned_image_path=cleaned_image_path,
            blocks=blocks,
            output_path=output_path,
            save_output=save_output,
        )


def run_typeset_pipeline(
    cleaned_image_path: str | Path = DEFAULT_OUTPUTS_DIR / "cleaned.png",
    translated_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "translated_result.json",
    output_path: str | Path = DEFAULT_OUTPUTS_DIR / "final_translated.png",
    font_path: Optional[str | Path] = None,
    font_scale: float = 1.0,
) -> TypesetResult:
    typesetter = MangaTypesetter(font_path=font_path, font_scale=font_scale)
    return typesetter.render_from_json(
        cleaned_image_path=cleaned_image_path,
        translated_json_path=translated_json_path,
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="3단계: 2-Pass 폰트 균일화 한국어 만화 식자 테스트")
    parser.add_argument("--cleaned", type=str, default=str(DEFAULT_OUTPUTS_DIR / "cleaned.png"))
    parser.add_argument("--translated-json", type=str, default=str(DEFAULT_OUTPUTS_DIR / "translated_result.json"))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUTS_DIR / "final_translated.png"))
    parser.add_argument("--font", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0, help="전체 폰트 크기 배율 (0.8 ~ 1.3)")
    parser.add_argument("--stroke", type=int, default=2)
    args = parser.parse_args()

    ensure_default_manga_fonts()
    typesetter = MangaTypesetter(font_path=args.font, font_scale=args.scale, stroke_width=args.stroke)
    result = typesetter.render_from_json(
        cleaned_image_path=args.cleaned,
        translated_json_path=args.translated_json,
        output_path=args.output,
    )
    print(f"식자 완료: {result.rendered_count}개 (폰트: {result.font_path}) -> {result.output_path}")


if __name__ == "__main__":
    main()
