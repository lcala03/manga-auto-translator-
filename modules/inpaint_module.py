"""
2단계 핵심 모듈 (1/2): 하이브리드 만화 글씨 지우기(인페인팅) 모듈

[핵심 설계 포인트]
1. 1단계(`modules/ocr_module.py`)가 생성한 `bbox` 좌표, `text_mask`, `outputs/ocr_result.json`을
   그대로 이어받아 원본 일본어 글씨를 깔끔하게 제거한 클린본(`outputs/cleaned.png`)을 생성합니다.
2. 속도·퀄리티 하이브리드 최적화:
   - 각 텍스트 영역(bbox) 주변 배경 픽셀의 색상 표준편차(std)를 분석합니다.
   - 말풍선 내부처럼 주변이 거의 단색(흰색 등)이면 무거운 LaMa 추론 대신
     주변 배경의 중앙값(median) 색상으로 즉시 채워 빠르고 깔끔하게 처리합니다.
   - 스크린톤, 그라데이션, 캐릭터/배경 그림 위에 얹힌 복잡한 영역만
     PyTorch 기반 LaMa(`simple-lama-inpainting`, CUDA 가속)로 정교하게 인페인팅합니다.
3. 마스크 확장(dilation)을 적용해 원본 글씨 테두리의 안티앨리어싱 잔상이 남지 않게 합니다.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_module import (
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SAMPLES_DIR,
    OCRPipelineResult,
    TextBlock,
    _imread_unicode,
    _imwrite_unicode,
    get_best_device,
)


# ==============================================================================
# 인페인팅 결과 데이터 구조 (3단계 한국어 식자 모듈과의 표준 인터페이스)
# ==============================================================================
@dataclass
class InpaintResult:
    """2단계 인페인팅 실행 결과."""

    image_path: str
    cleaned_image_bgr: np.ndarray                 # 글씨가 제거된 클린본 BGR 이미지 (H, W, 3)
    cleaned_path: Optional[str] = None            # 저장된 outputs/cleaned.png 경로
    solid_filled_ids: List[int] = field(default_factory=list)    # 단색 채우기로 처리된 블록 ID 목록
    lama_inpainted_ids: List[int] = field(default_factory=list)  # LaMa 모델로 인페인팅된 블록 ID 목록
    used_lama: bool = False                       # 실제 LaMa 추론이 실행되었는지 여부


# ==============================================================================
# 하이브리드 인페인터 클래스
# ==============================================================================
class MangaInpainter:
    """
    단색 배경 고속 채우기 + 복잡 배경 LaMa 인페인팅을 결합한 하이브리드 글씨 제거기.

    LaMa 모델(`SimpleLama`)은 실제 복잡한 배경이 감지될 때만 지연 로드(Lazy Loading)하므로
    단색 말풍선 위주의 페이지는 VRAM 점유 없이 매우 빠르게 처리됩니다.
    """

    def __init__(
        self,
        dilation_kernel: int = 7,
        dilation_iterations: int = 1,
        border_margin: int = 10,
        solid_std_threshold: float = 12.0,
        solid_outlier_ratio: float = 0.08,
        force_lama: bool = False,
        force_cpu: bool = False,
    ) -> None:
        """
        Args:
            dilation_kernel: 원본 글씨 테두리 잔상을 막기 위한 마스크 확장 커널 크기 (홀수 권장).
            dilation_iterations: 마스크 확장 반복 횟수.
            border_margin: 텍스트 영역 주변 배경색을 샘플링할 여백 크기(px).
            solid_std_threshold: 주변 배경 픽셀의 채널 평균 표준편차가 이 값 이하이면 단색으로 판정.
            solid_outlier_ratio: 주변 배경 중 중앙값과 크게 다른 픽셀 비율이 이 값 이하일 때만 단색으로 판정.
            force_lama: True이면 단색 최적화 없이 모든 마스크 영역을 LaMa로 인페인팅.
            force_cpu: True이면 GPU 대신 CPU로 LaMa 실행.
        """
        self.dilation_kernel = dilation_kernel
        self.dilation_iterations = dilation_iterations
        self.border_margin = border_margin
        self.solid_std_threshold = solid_std_threshold
        self.solid_outlier_ratio = solid_outlier_ratio
        self.force_lama = force_lama
        self.device = get_best_device(force_cpu=force_cpu)

        # LaMa 모델은 실제로 필요한 시점에 1회만 로드 (Lazy Initialization)
        self._lama_model = None

    def _get_lama_model(self):
        """`simple-lama-inpainting` 모델을 최초 필요 시 1회 로드합니다."""
        if self._lama_model is None:
            try:
                from simple_lama_inpainting import SimpleLama
            except ImportError as exc:
                raise ImportError(
                    "simple-lama-inpainting 패키지가 설치되어 있지 않습니다.\n"
                    "`pip install simple-lama-inpainting` 명령어로 설치해 주세요."
                ) from exc

            print(
                f"[MangaInpainter] SimpleLama 모델 로드 중... (device={self.device.upper()})\n"
                "  ※ 최초 실행 시 LaMa 인페인팅 모델(~200MB)을 자동 다운로드합니다.",
                flush=True,
            )
            try:
                if self.device == "cuda" and not torch.cuda.is_available():
                    self.device = "cpu"
                # simple-lama-inpainting은 torch.device를 인자로 받아 GPU/CPU를 선택합니다.
                self._lama_model = SimpleLama(device=torch.device(self.device))
            except Exception as exc:
                if self.device != "cpu":
                    print(
                        f"[MangaInpainter] SimpleLama CUDA 로드 실패({exc}) → CPU 모드로 자동 전환합니다.",
                        flush=True,
                    )
                    self.device = "cpu"
                    self._lama_model = SimpleLama(device=torch.device("cpu"))
                else:
                    raise
            print(f"[MangaInpainter] SimpleLama 모델 로드 완료! (device={self.device.upper()})", flush=True)
        return self._lama_model

    def _dilate_mask(self, text_mask: np.ndarray) -> np.ndarray:
        """이진 텍스트 마스크(0/255)를 살짝 확장해 글씨 외곽 잔상을 방지합니다."""
        binary = (text_mask > 127).astype(np.uint8) * 255
        if self.dilation_kernel <= 1 or self.dilation_iterations <= 0:
            return binary

        k = self.dilation_kernel if self.dilation_kernel % 2 == 1 else self.dilation_kernel + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(binary, kernel, iterations=self.dilation_iterations)

    def _analyze_surrounding_background(
        self,
        image_bgr: np.ndarray,
        dilated_mask: np.ndarray,
        bbox: Sequence[int],
    ) -> Tuple[bool, np.ndarray]:
        """
        특정 텍스트 블록(`bbox`) 주변 배경이 단색(말풍선 내부 등)인지 복잡한 배경인지 판별합니다.

        Returns:
            (is_solid, fill_color_bgr):
                - is_solid: 주변 배경이 거의 단색이면 True, 스크린톤/그림 등 복잡하면 False
                - fill_color_bgr: 단색 채우기에 사용할 주변 배경의 중앙값 BGR 색상 (uint8[3])
        """
        img_h, img_w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # bbox를 사방으로 border_margin만큼 넓혀 주변 배경 샘플링 영역(ROI) 지정
        rx1 = max(0, x1 - self.border_margin)
        ry1 = max(0, y1 - self.border_margin)
        rx2 = min(img_w, x2 + self.border_margin)
        ry2 = min(img_h, y2 + self.border_margin)

        roi_img = image_bgr[ry1:ry2, rx1:rx2]
        roi_mask = dilated_mask[ry1:ry2, rx1:rx2]

        # 마스크가 아닌 순수 주변 배경 픽셀(roi_mask == 0)만 추출
        bg_pixels = roi_img[roi_mask == 0]
        if len(bg_pixels) < 16:
            # 주변 배경 픽셀이 너무 적으면 안전하게 LaMa로 위임
            return False, np.array([255, 255, 255], dtype=np.uint8)

        # 중앙값 색상 및 표준편차 계산
        median_bgr = np.median(bg_pixels, axis=0)
        std_per_channel = np.std(bg_pixels.astype(np.float32), axis=0)
        mean_std = float(np.mean(std_per_channel))

        # 중앙값에서 크게 벗어난 픽셀(선화, 스크린톤 점 등)의 비율 확인
        diff = np.abs(bg_pixels.astype(np.float32) - median_bgr.astype(np.float32))
        max_channel_diff = np.max(diff, axis=1)
        outlier_ratio = float(np.mean(max_channel_diff > 25.0))

        is_solid = (mean_std <= self.solid_std_threshold) and (outlier_ratio <= self.solid_outlier_ratio)
        return is_solid, np.clip(np.round(median_bgr), 0, 255).astype(np.uint8)

    def _run_lama(self, image_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        """LaMa 모델을 호출해 mask_u8(255 영역)을 인페인팅하고 원본 해상도 BGR 이미지를 반환합니다."""
        orig_h, orig_w = image_bgr.shape[:2]
        lama = self._get_lama_model()

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        pil_mask = Image.fromarray(mask_u8, mode="L")

        # SimpleLama는 내부적으로 8의 배수 패딩 후 추론해 PIL RGB 이미지를 반환합니다.
        result_pil = lama(pil_img, pil_mask)
        result_rgb = np.array(result_pil)

        # 혹시 모델 내부 패딩으로 크기가 미세하게 달라진 경우 원본 크기로 정확히 보정
        if result_rgb.shape[0] != orig_h or result_rgb.shape[1] != orig_w:
            result_rgb = cv2.resize(result_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

        # 마스크 바깥 영역은 100% 원본 픽셀을 유지해 화질 저하를 방지
        final_bgr = image_bgr.copy()
        mask_bool = mask_u8 > 127
        final_bgr[mask_bool] = result_bgr[mask_bool]
        return final_bgr

    def inpaint_patch(
        self,
        image_bgr: np.ndarray,
        mask_u8: np.ndarray,
        mode: str = "lama",
        fill_bgr: Tuple[int, int, int] = (255, 255, 255),
        roi_pad: int = 64,
    ) -> np.ndarray:
        """
        편집기 수동 지우개 브러시용 부분 인페인팅 메서드.

        Args:
            image_bgr: 현재 클린본 BGR 이미지 (H, W, 3)
            mask_u8: 수정할 영역 마스크 (H, W, uint8, 255=수정 대상)
            mode: "solid"(단색 덮기) 또는 "lama"(선택 영역 LaMa 부분 재인페인팅)
            fill_bgr: mode=="solid"일 때 채울 BGR 색상
            roi_pad: LaMa 부분 추론 시 마스크 주변 컨텍스트 패딩(px)
        """
        img_h, img_w = image_bgr.shape[:2]
        if mask_u8.ndim == 3:
            mask_u8 = cv2.cvtColor(mask_u8, cv2.COLOR_BGR2GRAY)
        if mask_u8.shape[:2] != (img_h, img_w):
            mask_u8 = cv2.resize(mask_u8, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

        binary = (mask_u8 > 127).astype(np.uint8) * 255
        if not np.any(binary > 0):
            return image_bgr.copy()

        result = image_bgr.copy()
        if str(mode).strip().lower() == "solid":
            b, g, r = (int(fill_bgr[0]), int(fill_bgr[1]), int(fill_bgr[2]))
            result[binary > 0] = np.array([b, g, r], dtype=np.uint8)
            return result

        # LaMa 부분 재인페인팅: 마스크 bounding box + 컨텍스트 패딩 ROI만 잘라 고속 추론
        ys, xs = np.where(binary > 0)
        x1 = max(0, int(xs.min()) - roi_pad)
        y1 = max(0, int(ys.min()) - roi_pad)
        x2 = min(img_w, int(xs.max()) + 1 + roi_pad)
        y2 = min(img_h, int(ys.max()) + 1 + roi_pad)

        roi_img = result[y1:y2, x1:x2]
        roi_mask = binary[y1:y2, x1:x2]
        inpainted_roi = self._run_lama(roi_img, roi_mask)
        result[y1:y2, x1:x2] = inpainted_roi
        return result

    def inpaint(
        self,
        image_path: str | Path,
        text_mask: np.ndarray,
        blocks: Sequence[TextBlock | dict],
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> InpaintResult:
        """
        원본 이미지와 1단계 탐지 결과(text_mask, blocks)를 받아 일본어 글씨를 지웁니다.

        Args:
            image_path: 원본 만화 이미지 경로
            text_mask: 1단계에서 추출한 텍스트 이진 마스크 (H, W, uint8)
            blocks: 1단계 텍스트 블록 리스트 (TextBlock 객체 또는 {"id": ..., "bbox": [...]} dict)
            output_path: 클린본 저장 경로 (None이면 `outputs/cleaned.png`)
            save_output: 디스크에 저장할지 여부

        Returns:
            InpaintResult: 클린본 이미지 배열 및 각 블록 처리 방식 요약
        """
        image_path = Path(image_path)
        image_bgr = _imread_unicode(image_path)
        img_h, img_w = image_bgr.shape[:2]

        # 마스크 해상도가 원본 이미지와 다르면 보정
        if text_mask.ndim == 3:
            text_mask = cv2.cvtColor(text_mask, cv2.COLOR_BGR2GRAY)
        if text_mask.shape[:2] != (img_h, img_w):
            text_mask = cv2.resize(text_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

        # Step 1: 마스크 확장 후, 실제 탐지된 텍스트 블록(bbox) 내부로만 제한
        # (만화 제목 로고·배경 그림 위에 잘못 잡힌 미세 seg 노이즈가 LaMa로 지워져 뭉개지는 현상 방지)
        dilated_mask = self._dilate_mask(text_mask)
        block_roi_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        pad = max(10, self.dilation_kernel + 4)
        for block in blocks:
            bbox = block.bbox if isinstance(block, TextBlock) else block["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bx1 = max(0, x1 - pad)
            by1 = max(0, y1 - pad)
            bx2 = min(img_w, x2 + pad)
            by2 = min(img_h, y2 + pad)
            block_roi_mask[by1:by2, bx1:bx2] = 255

        dilated_mask = cv2.bitwise_and(dilated_mask, block_roi_mask)

        # 작업용 이미지 및 LaMa에 넘길 잔여 마스크 복사
        cleaned_bgr = image_bgr.copy()
        lama_mask = dilated_mask.copy()

        solid_filled_ids: List[int] = []
        lama_inpainted_ids: List[int] = []

        # Step 2: 블록별 배경 복잡도 판별 → 단색 영역은 즉시 채우기, 복잡 영역은 LaMa 마스크에 유지
        for idx, block in enumerate(blocks, start=1):
            if isinstance(block, TextBlock):
                block_id = block.id
                bbox = block.bbox
            else:
                block_id = int(block.get("id", idx))
                bbox = block["bbox"]

            x1, y1, x2, y2 = [int(v) for v in bbox]
            # 1단계 마스크 + 2단계 dilation으로 확장된 픽셀이 bbox 경계를 넘을 수 있으므로 충분한 패딩 적용
            pad = max(10, self.dilation_kernel + 4)
            bx1 = max(0, x1 - pad)
            by1 = max(0, y1 - pad)
            bx2 = min(img_w, x2 + pad)
            by2 = min(img_h, y2 + pad)

            if self.force_lama:
                is_solid = False
                fill_color = np.array([255, 255, 255], dtype=np.uint8)
            else:
                is_solid, fill_color = self._analyze_surrounding_background(
                    image_bgr=image_bgr,
                    dilated_mask=dilated_mask,
                    bbox=[bx1, by1, bx2, by2],
                )

            if is_solid:
                # 단색 배경: 해당 영역의 마스크 픽셀만 주변 중앙값 색상으로 고속 채우기
                region_mask = dilated_mask[by1:by2, bx1:bx2] > 127
                region_img = cleaned_bgr[by1:by2, bx1:bx2]
                region_img[region_mask] = fill_color
                cleaned_bgr[by1:by2, bx1:bx2] = region_img

                # 이미 단색 채우기가 끝난 영역은 LaMa 마스크에서 제외
                lama_mask[by1:by2, bx1:bx2][region_mask] = 0
                solid_filled_ids.append(block_id)
            else:
                lama_inpainted_ids.append(block_id)

        # Step 3: LaMa가 필요한 영역이 남아있다면 LaMa 모델 1회 추론으로 일괄 처리
        used_lama = bool(np.any(lama_mask > 127))
        if used_lama:
            cleaned_bgr = self._run_lama(cleaned_bgr, lama_mask)

        # Step 4: 클린본 이미지 저장
        saved_path: Optional[str] = None
        if save_output:
            target_path = Path(output_path) if output_path else (DEFAULT_OUTPUTS_DIR / "cleaned.png")
            _imwrite_unicode(target_path, cleaned_bgr)
            saved_path = str(target_path)

        return InpaintResult(
            image_path=str(image_path),
            cleaned_image_bgr=cleaned_bgr,
            cleaned_path=saved_path,
            solid_filled_ids=solid_filled_ids,
            lama_inpainted_ids=lama_inpainted_ids,
            used_lama=used_lama,
        )

    def inpaint_from_ocr_result(
        self,
        ocr_result: OCRPipelineResult,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> InpaintResult:
        """1단계 `OCRPipelineResult` 객체를 그대로 받아 인페인팅을 수행하는 편의 메서드."""
        return self.inpaint(
            image_path=ocr_result.image_path,
            text_mask=ocr_result.text_mask,
            blocks=ocr_result.blocks,
            output_path=output_path,
            save_output=save_output,
        )

    def inpaint_from_json(
        self,
        ocr_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "ocr_result.json",
        mask_path: Optional[str | Path] = None,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> InpaintResult:
        """1단계가 저장한 `outputs/ocr_result.json`과 마스크 파일을 읽어 인페인팅을 수행합니다."""
        json_path = Path(ocr_json_path)
        if not json_path.exists():
            raise FileNotFoundError(
                f"1단계 OCR 결과 파일이 없습니다: {json_path}\n"
                "먼저 `python modules/ocr_module.py`를 실행해 주세요."
            )

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        image_path = data["image_path"]
        resolved_mask_path = Path(mask_path) if mask_path else Path(
            data.get("mask_image_path") or (json_path.parent / "text_mask.png")
        )
        if not resolved_mask_path.exists():
            raise FileNotFoundError(f"텍스트 마스크 파일이 없습니다: {resolved_mask_path}")

        mask_img = cv2.imdecode(np.fromfile(str(resolved_mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise ValueError(f"마스크 이미지를 읽을 수 없습니다: {resolved_mask_path}")

        return self.inpaint(
            image_path=image_path,
            text_mask=mask_img,
            blocks=data.get("blocks", []),
            output_path=output_path,
            save_output=save_output,
        )


# ==============================================================================
# 간편 호출 함수
# ==============================================================================
def run_inpaint_pipeline(
    ocr_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "ocr_result.json",
    output_path: str | Path = DEFAULT_OUTPUTS_DIR / "cleaned.png",
    force_lama: bool = False,
    force_cpu: bool = False,
) -> InpaintResult:
    """1단계 `ocr_result.json`을 읽어 클린본(`outputs/cleaned.png`)을 생성합니다."""
    inpainter = MangaInpainter(force_lama=force_lama, force_cpu=force_cpu)
    return inpainter.inpaint_from_json(ocr_json_path=ocr_json_path, output_path=output_path)


# ==============================================================================
# 단독 실행 테스트용 CLI (`python modules/inpaint_module.py`)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="2단계(1/2): 하이브리드 LaMa 만화 글씨 지우기(인페인팅) 테스트"
    )
    parser.add_argument(
        "--ocr-json",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR / "ocr_result.json"),
        help="1단계 OCR 결과 JSON 경로 (기본값: outputs/ocr_result.json)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR / "cleaned.png"),
        help="클린본 이미지 저장 경로 (기본값: outputs/cleaned.png)",
    )
    parser.add_argument(
        "--dilation",
        type=int,
        default=7,
        help="마스크 확장 커널 크기 (기본값: 7)",
    )
    parser.add_argument(
        "--force-lama",
        action="store_true",
        help="단색 배경 고속 채우기 없이 모든 영역을 LaMa로 강제 인페인팅",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="GPU 대신 CPU로 강제 실행",
    )
    args = parser.parse_args()

    inpainter = MangaInpainter(
        dilation_kernel=args.dilation,
        force_lama=args.force_lama,
        force_cpu=args.cpu,
    )
    result = inpainter.inpaint_from_json(
        ocr_json_path=args.ocr_json,
        output_path=args.output,
    )

    print("\n================ [인페인팅 결과] ================")
    print(f"  - 원본 이미지        : {result.image_path}")
    print(f"  - 클린본 저장 경로   : {result.cleaned_path}")
    print(f"  - 단색 고속 채우기   : {len(result.solid_filled_ids)}개 블록 {result.solid_filled_ids}")
    print(f"  - LaMa 정교 인페인팅 : {len(result.lama_inpainted_ids)}개 블록 {result.lama_inpainted_ids}")
    print(f"  - LaMa 모델 호출 여부: {result.used_lama}")


if __name__ == "__main__":
    # `python modules/inpaint_module.py`로 직접 실행할 때 상대 import 문제 방지
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from modules.inpaint_module import main as _pkg_main
        _pkg_main()
    else:
        main()
