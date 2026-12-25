"""
3단계 핵심 모듈: 한국어 식자(Typesetting) 렌더링 모듈

[핵심 설계 포인트]
1. 2단계 결과물(`outputs/cleaned.png`, `outputs/translated_result.json`)을 입력받아
   말풍선(`bbox`) 위치에 한국어 번역문을 자연스럽게 식자하여 `outputs/final_translated.png`를 생성합니다.
2. 폰트 자동 탐색:
   - `fonts/` 폴더에 사용자가 넣어둔 한국어 폰트(`.ttf`, `.otf`, `.ttc`)를 최우선 사용합니다.
   - `fonts/`가 비어 있으면 Windows 기본 한국어 폰트(나눔고딕, 맑은 고딕 Bold, 한컴 고딕 등)로 자동 폴백합니다.
3. 자동 줄바꿈 + 최적 폰트 크기 계산:
   - 박스 크기(`bbox`)와 세로로 긴 일본 만화 말풍선 비율을 고려해,
     글자가 넘치지 않으면서 가장 읽기 좋은 최대 폰트 크기를 자동으로 찾습니다.
   - 어절(띄어쓰기) 단위 줄바꿈을 우선하고, 긴 단어는 글자 단위로 자연스럽게 나눕니다.
4. 가독성 최적화:
   - 수평/수직 중앙 정렬 + 말풍선 배경 밝기에 따라 글자색(검정/흰색) 및 외곽선(stroke)을 자동 선택합니다.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    PROJECT_ROOT,
    _imread_unicode,
    _imwrite_unicode,
)
from modules.translate_module import TranslatedBlock, TranslationResult


# ==============================================================================
# 기본 경로 및 한국어 폰트 탐색 유틸리티
# ==============================================================================
DEFAULT_FONTS_DIR = PROJECT_ROOT / "fonts"

# OS별 기본 한국어 시스템 폰트 후보 (Windows / macOS / Linux 공통 지원)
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
    # Linux (Ubuntu/Debian/Docker/HF Spaces)
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
]


def _sanitize_manga_text(text: str) -> str:
    """일부 폰트에서 □(두부)로 깨질 수 있는 일본어 특수기호를 표준 기호로 정규화합니다."""
    replacements = {
        "～": "~",
        "〜": "~",
        "…": "...",
        "‥": "..",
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
    return text


def list_available_korean_fonts(fonts_dir: str | Path = DEFAULT_FONTS_DIR) -> List[str]:
    """
    `fonts/` 폴더와 Windows 시스템 폰트에서 사용 가능한 한국어 폰트 경로 목록을 반환합니다.
    (Gradio 웹 UI 폰트 선택 드롭다운 및 기본 폰트 자동 선택에 사용)
    """
    found: List[str] = []
    valid_exts = {".ttf", ".otf", ".ttc"}

    # 1순위: 프로젝트 fonts/ 폴더 내 사용자 폰트
    fdir = Path(fonts_dir)
    if fdir.is_dir():
        for p in sorted(fdir.iterdir()):
            if p.is_file() and p.suffix.lower() in valid_exts:
                found.append(str(p))

    # 2순위: OS 기본 한국어 시스템 폰트 (Windows / macOS / Linux)
    for sys_font in SYSTEM_KOREAN_FONT_CANDIDATES:
        if Path(sys_font).is_file() and sys_font not in found:
            found.append(sys_font)

    return found


def find_default_korean_font(fonts_dir: str | Path = DEFAULT_FONTS_DIR) -> str:
    """사용 가능한 기본 한국어 폰트 경로를 반환합니다."""
    fonts = list_available_korean_fonts(fonts_dir)
    if not fonts:
        raise FileNotFoundError(
            f"사용 가능한 한국어 폰트를 찾을 수 없습니다.\n"
            f"`{fonts_dir}` 폴더에 한국어 폰트 파일(.ttf 또는 .otf)을 넣어주세요."
        )
    return fonts[0]


# ==============================================================================
# 식자 결과 데이터 구조
# ==============================================================================
@dataclass
class TypesetResult:
    """3단계 한국어 식자 최종 결과."""

    cleaned_image_path: str
    final_image_bgr: np.ndarray
    output_path: Optional[str] = None
    font_path: Optional[str] = None
    rendered_count: int = 0


# ==============================================================================
# 한국어 식자 렌더러 클래스
# ==============================================================================
class MangaTypesetter:
    """
    클린본 이미지(`cleaned.png`) 위에 번역된 한국어 대사를 말풍선 크기에 맞춰
    자동 줄바꿈·최적 크기 조절·중앙 정렬·외곽선 처리하여 렌더링하는 클래스.
    """

    def __init__(
        self,
        font_path: Optional[str | Path] = None,
        fonts_dir: str | Path = DEFAULT_FONTS_DIR,
        min_font_size: int = 14,
        max_font_size: int = 56,
        line_spacing_ratio: float = 1.25,
        stroke_width: int = 2,
        padding_ratio: float = 0.06,
    ) -> None:
        """
        Args:
            font_path: 사용할 한국어 폰트 파일 경로. None이면 `fonts/` 또는 Windows 기본 폰트 자동 선택.
            fonts_dir: 프로젝트 폰트 폴더 경로.
            min_font_size: 자동 크기 조절 시 허용할 최소 폰트 크기(px).
            max_font_size: 자동 크기 조절 시 허용할 최대 폰트 크기(px).
            line_spacing_ratio: 줄 간격 배수 (1.25 = 폰트 크기의 1.25배).
            stroke_width: 글자 외곽선(테두리) 두께(px). 0이면 외곽선 없음.
            padding_ratio: 박스 내부 상하좌우 여백 비율.
        """
        self.font_path = str(font_path) if font_path else find_default_korean_font(fonts_dir)
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.line_spacing_ratio = line_spacing_ratio
        self.stroke_width = stroke_width
        self.padding_ratio = padding_ratio

    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(self.font_path, size=max(1, int(size)))

    @staticmethod
    def _measure_text(
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont,
        stroke_width: int = 0,
    ) -> Tuple[int, int]:
        """단일 문자열의 실제 픽셀 너비와 높이를 반환합니다."""
        if not text:
            return 0, 0
        bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    def _wrap_korean_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont,
        max_width: int,
    ) -> List[str]:
        """
        한국어 텍스트를 `max_width` 안에 들어가도록 줄바꿈합니다.
        어절(공백) 단위 줄바꿈을 우선하고, 한 어절이 `max_width`를 넘으면 글자 단위로 분할합니다.
        """
        lines: List[str] = []
        paragraphs = text.replace("\r\n", "\n").split("\n")

        for para in paragraphs:
            para = para.strip()
            if not para:
                lines.append("")
                continue

            words = para.split(" ")
            current_line = ""

            for word in words:
                candidate = f"{current_line} {word}".strip() if current_line else word
                cand_w, _ = self._measure_text(draw, candidate, font, self.stroke_width)

                if cand_w <= max_width:
                    current_line = candidate
                else:
                    if current_line:
                        lines.append(current_line)
                        current_line = ""

                    # 단일 어절 자체가 max_width보다 넓으면 글자 단위로 강제 줄바꿈
                    word_w, _ = self._measure_text(draw, word, font, self.stroke_width)
                    if word_w <= max_width:
                        current_line = word
                    else:
                        chunk = ""
                        for ch in word:
                            test_chunk = chunk + ch
                            tw, _ = self._measure_text(draw, test_chunk, font, self.stroke_width)
                            if tw <= max_width or not chunk:
                                chunk = test_chunk
                            else:
                                lines.append(chunk)
                                chunk = ch
                        current_line = chunk

            if current_line:
                lines.append(current_line)

        return lines or [text]

    def _expand_narrow_vertical_box(
        self,
        bbox: Sequence[int],
        img_w: int,
        img_h: int,
    ) -> Tuple[int, int, int, int]:
        """
        일본 만화는 세로쓰기이기 때문에 탐지된 텍스트 `bbox`가 가로로 매우 좁고 세로로 긴 경우가 많습니다.
        한국어 가로쓰기를 보기 좋게 배치하기 위해, 세로로 매우 긴 박스(`h > w * 1.4`)는
        중심을 유지하면서 가로 폭을 자연스럽게 소폭 확장합니다(말풍선 내부 여백 활용).
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        if bh > bw * 1.4:
            # 세로로 긴 1~2줄 일본어 텍스트 영역은 한국어 가로쓰기에 맞게 가로 폭을 충분히 완화
            target_w = min(int(bw * 3.2), int(bh * 0.68))
            if target_w > bw:
                cx = (x1 + x2) / 2.0
                x1 = max(0, int(round(cx - target_w / 2.0)))
                x2 = min(img_w, int(round(cx + target_w / 2.0)))

        return x1, y1, x2, y2

    def _fit_text_in_box(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        box_w: int,
        box_h: int,
    ) -> Tuple[ImageFont.FreeTypeFont, List[str], int]:
        """
        주어진 `(box_w, box_h)` 안에 텍스트가 깔끔하게 들어가는 최대 폰트 크기와
        줄바꿈 결과를 계산합니다.
        """
        usable_w = max(20, int(box_w * (1.0 - self.padding_ratio * 2)))
        usable_h = max(20, int(box_h * (1.0 - self.padding_ratio * 2)))

        # 상한 폰트 크기: 박스 단변과 max_font_size 중 작은 값
        upper = min(self.max_font_size, max(self.min_font_size, int(min(usable_w, usable_h) * 0.55)))
        lower = self.min_font_size

        best_size = lower
        best_lines = [text]

        # 큰 폰트부터 내려오며 박스 내부에 정확히 들어가는 첫 번째 크기를 선택
        for size in range(upper, lower - 1, -1):
            font = self._load_font(size)
            lines = self._wrap_korean_text(draw, text, font, usable_w)

            line_heights = []
            max_line_w = 0
            for ln in lines:
                lw, lh = self._measure_text(draw, ln if ln else "가", font, self.stroke_width)
                max_line_w = max(max_line_w, lw)
                line_heights.append(max(lh, size))

            line_step = int(round(size * self.line_spacing_ratio))
            total_h = (len(lines) - 1) * line_step + (line_heights[-1] if line_heights else size)

            if max_line_w <= usable_w and total_h <= usable_h:
                best_size = size
                best_lines = lines
                break
        else:
            font = self._load_font(best_size)
            best_lines = self._wrap_korean_text(draw, text, font, usable_w)

        return self._load_font(best_size), best_lines, best_size

    @staticmethod
    def _pick_colors(
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """
        말풍선 내부 배경의 평균 밝기를 측정해 가장 잘 보이는 (글자색 RGB, 외곽선색 RGB)를 반환합니다.
        """
        x1, y1, x2, y2 = bbox
        roi = image_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return (15, 15, 15), (255, 255, 255)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))

        if mean_luma >= 120.0:
            # 밝은 배경(일반 흰 말풍선): 진한 검정 글씨 + 흰색 외곽선
            return (15, 15, 15), (255, 255, 255)
        # 어두운 배경(검은 말풍선/어두운 컷): 흰색 글씨 + 검정 외곽선
        return (255, 255, 255), (15, 15, 15)

    def render(
        self,
        cleaned_image_path: str | Path,
        blocks: Sequence[TranslatedBlock | Dict[str, Any]],
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TypesetResult:
        """
        클린본 이미지 위에 번역된 한국어 대사들을 식자합니다.

        Args:
            cleaned_image_path: 2단계에서 글씨를 지운 클린본 이미지 경로 (`outputs/cleaned.png`)
            blocks: 번역된 블록 리스트 (`TranslatedBlock` 또는 `{"bbox": ..., "translated": ...}` dict)
            output_path: 최종 역식본 저장 경로 (None이면 `outputs/final_translated.png`)
            save_output: 디스크에 저장할지 여부

        Returns:
            TypesetResult
        """
        cleaned_path = Path(cleaned_image_path)
        image_bgr = _imread_unicode(cleaned_path)
        img_h, img_w = image_bgr.shape[:2]

        # Pillow RGB 캔버스 생성
        pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        rendered_count = 0

        for blk in blocks:
            if isinstance(blk, TranslatedBlock):
                text = blk.translated.strip()
                bbox = blk.bbox
            else:
                text = str(blk.get("translated", blk.get("text", ""))).strip()
                bbox = blk.get("bbox")

            if not text or not bbox or len(bbox) != 4:
                continue

            text = _sanitize_manga_text(text)

            # 세로로 좁은 일본어 텍스트 박스는 한국어 가로쓰기에 맞게 가로 폭 소폭 완화
            x1, y1, x2, y2 = self._expand_narrow_vertical_box(bbox, img_w, img_h)
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)

            font, lines, font_size = self._fit_text_in_box(draw, text, box_w, box_h)
            text_color, stroke_color = self._pick_colors(image_bgr, (x1, y1, x2, y2))

            # 전체 텍스트 블록 높이 계산 후 박스 수직 중앙 배치
            line_step = int(round(font_size * self.line_spacing_ratio))
            total_text_h = (len(lines) - 1) * line_step + font_size
            start_y = y1 + (box_h - total_text_h) / 2.0

            for idx, line in enumerate(lines):
                if not line:
                    continue
                lw, _ = self._measure_text(draw, line, font, self.stroke_width)
                # 각 줄 수평 중앙 정렬
                draw_x = x1 + (box_w - lw) / 2.0
                draw_y = start_y + idx * line_step

                draw.text(
                    (draw_x, draw_y),
                    line,
                    font=font,
                    fill=text_color,
                    stroke_width=self.stroke_width,
                    stroke_fill=stroke_color if self.stroke_width > 0 else None,
                )

            rendered_count += 1

        final_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        saved_path: Optional[str] = None
        if save_output:
            target_path = Path(output_path) if output_path else (DEFAULT_OUTPUTS_DIR / "final_translated.png")
            _imwrite_unicode(target_path, final_bgr)
            saved_path = str(target_path)

        return TypesetResult(
            cleaned_image_path=str(cleaned_path),
            final_image_bgr=final_bgr,
            output_path=saved_path,
            font_path=self.font_path,
            rendered_count=rendered_count,
        )

    def render_from_translation_result(
        self,
        cleaned_image_path: str | Path,
        translation_result: TranslationResult,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TypesetResult:
        """2단계 `TranslationResult` 객체를 그대로 받아 식자하는 편의 메서드."""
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
        """`outputs/cleaned.png`와 `outputs/translated_result.json`을 읽어 최종 역식본을 생성합니다."""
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


# ==============================================================================
# 간편 호출 함수
# ==============================================================================
def run_typeset_pipeline(
    cleaned_image_path: str | Path = DEFAULT_OUTPUTS_DIR / "cleaned.png",
    translated_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "translated_result.json",
    output_path: str | Path = DEFAULT_OUTPUTS_DIR / "final_translated.png",
    font_path: Optional[str | Path] = None,
) -> TypesetResult:
    """2단계 결과물에서 3단계 최종 역식본(`outputs/final_translated.png`)을 생성합니다."""
    typesetter = MangaTypesetter(font_path=font_path)
    return typesetter.render_from_json(
        cleaned_image_path=cleaned_image_path,
        translated_json_path=translated_json_path,
        output_path=output_path,
    )


# ==============================================================================
# 단독 실행 테스트용 CLI (`python modules/typeset_module.py`)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="3단계: 한국어 만화 식자(Typesetting) 테스트"
    )
    parser.add_argument(
        "--cleaned",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR / "cleaned.png"),
        help="2단계 클린본 이미지 경로 (기본값: outputs/cleaned.png)",
    )
    parser.add_argument(
        "--translated-json",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR / "translated_result.json"),
        help="2단계 번역 결과 JSON 경로 (기본값: outputs/translated_result.json)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR / "final_translated.png"),
        help="최종 역식본 이미지 저장 경로 (기본값: outputs/final_translated.png)",
    )
    parser.add_argument(
        "--font",
        type=str,
        default=None,
        help="사용할 한국어 폰트 경로 (미지정 시 fonts/ 또는 Windows 기본 폰트 자동 선택)",
    )
    parser.add_argument(
        "--stroke",
        type=int,
        default=2,
        help="글자 외곽선 두께(px) (기본값: 2)",
    )
    args = parser.parse_args()

    typesetter = MangaTypesetter(font_path=args.font, stroke_width=args.stroke)
    result = typesetter.render_from_json(
        cleaned_image_path=args.cleaned,
        translated_json_path=args.translated_json,
        output_path=args.output,
    )

    print("\n================ [3단계 식자 완료] ================")
    print(f"  - 사용 폰트       : {result.font_path}")
    print(f"  - 식자된 말풍선 수: {result.rendered_count}개")
    print(f"  - 최종 역식본 경로: {result.output_path}")


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from modules.typeset_module import main as _pkg_main
        _pkg_main()
    else:
        main()
