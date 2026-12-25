"""
1단계 핵심 모듈: 만화 텍스트 영역 탐지(comic-text-detector) + 읽기 순서 정렬 + 일본어 OCR(manga-ocr)

[모듈 설계 원칙]
- 추후 2단계(LaMa 인페인팅 + LLM 번역)와 매끄럽게 연결될 수 있도록
  입력/출력 데이터 구조(TextBlock, OCRPipelineResult)를 명확하게 분리했습니다.
- 텍스트 영역 좌표(bbox)뿐만 아니라, LaMa 인페인팅에 바로 넘길 수 있는
  픽셀 단위 텍스트 마스크(text_mask, 0/255 이진 이미지)를 함께 추출합니다.
- 모델 가중치(comic-text-detector.onnx)는 최초 실행 시 Hugging Face에서
  자동으로 `models/` 폴더에 다운로드됩니다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from manga_ocr import MangaOcr
from PIL import Image


# ==============================================================================
# 기본 경로 및 모델 설정 상수
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "samples"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Hugging Face에 공개된 comic-text-detector ONNX 모델 저장소 정보
CTD_HF_REPO_ID = "mayocream/comic-text-detector-onnx"
CTD_HF_FILENAME = "comic-text-detector.onnx"


# ==============================================================================
# 데이터 구조 정의 (2단계 인페인팅/번역 모듈과의 표준 인터페이스)
# ==============================================================================
@dataclass
class TextBlock:
    """탐지 및 OCR이 완료된 단일 텍스트(말풍선) 블록 정보."""

    id: int                # 일본 만화 읽기 순서 기준 번호 (1부터 시작)
    bbox: List[int]        # [x1, y1, x2, y2] 원본 이미지 기준 정수 픽셀 좌표
    text: str              # manga-ocr로 추출된 일본어 원문
    confidence: float      # 텍스트 영역 탐지 신뢰도 (0.0 ~ 1.0)

    def to_dict(self) -> dict:
        """JSON 직렬화를 위한 딕셔너리 변환."""
        data = asdict(self)
        data["confidence"] = round(float(self.confidence), 4)
        return data


@dataclass
class OCRPipelineResult:
    """1단계 OCR 파이프라인 전체 실행 결과 (2단계 모듈의 입력으로 바로 활용 가능)."""

    image_path: str
    image_width: int
    image_height: int
    blocks: List[TextBlock]
    text_mask: np.ndarray                 # (H, W) uint8 이진 마스크 (0=배경, 255=텍스트 영역)
    json_path: Optional[str] = None
    debug_image_path: Optional[str] = None
    mask_image_path: Optional[str] = None

    def to_json_dict(self) -> dict:
        """`ocr_result.json`에 저장할 딕셔너리 구조 생성."""
        return {
            "image_path": self.image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "mask_image_path": self.mask_image_path,
            "num_blocks": len(self.blocks),
            "blocks": [block.to_dict() for block in self.blocks],
        }


# ==============================================================================
# Windows 한글 경로 대응 이미지 입출력 유틸리티
# ==============================================================================
def _imread_unicode(image_path: str | Path) -> np.ndarray:
    """Windows 환경에서 한글/유니코드 경로가 포함된 이미지도 안전하게 BGR로 읽습니다."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"이미지를 디코딩할 수 없습니다. 지원되는 이미지 파일인지 확인하세요: {path}")
    return image_bgr


def _imwrite_unicode(output_path: str | Path, image: np.ndarray) -> None:
    """Windows 환경에서 한글/유니코드 경로가 포함되어도 안전하게 이미지를 저장합니다."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError(f"이미지 인코딩에 실패했습니다: {path}")
    encoded.tofile(str(path))


# ==============================================================================
# CUDA / ONNX Runtime 환경 준비 헬퍼
# ==============================================================================
def _prepare_onnx_cuda_dlls() -> None:
    """
    Windows에서 PyTorch(CUDA)와 onnxruntime-gpu를 함께 사용할 때
    CUDA/cuDNN DLL을 자동으로 찾을 수 있도록 경로를 보강합니다.
    """
    # onnxruntime 1.21+ 에서는 preload_dlls()를 제공함
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    if os.name == "nt":
        torch_lib_dir = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib_dir.is_dir():
            try:
                os.add_dll_directory(str(torch_lib_dir))
            except (AttributeError, OSError):
                pass


def get_best_device(force_cpu: bool = False) -> str:
    """CUDA GPU 사용 가능 여부를 확인해 'cuda' 또는 'cpu'를 반환합니다."""
    if not force_cpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ==============================================================================
# 텍스트 영역 탐지기: comic-text-detector (ONNX)
# ==============================================================================
class ComicTextDetector:
    """
    `comic-text-detector` ONNX 모델 래퍼 클래스.

    단일 추론으로 다음 두 가지 핵심 결과를 동시에 추출합니다:
    1. 텍스트 블록(말풍선/대사 영역)의 Bounding Box 리스트 [(bbox, confidence), ...]
    2. 추후 2단계 LaMa 인페인팅에 사용할 픽셀 단위 텍스트 마스크 (H, W, uint8)
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        input_size: int = 1024,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.5,
        mask_dilation_kernel: int = 5,
        device: Optional[str] = None,
        auto_download: bool = True,
    ) -> None:
        """
        Args:
            model_path: 직접 지정할 ONNX 모델 경로. None이면 `models/comic-text-detector.onnx` 사용.
            models_dir: 모델 가중치를 저장/탐색할 폴더 경로.
            input_size: 모델 입력 해상도 (comic-text-detector 기본값: 1024).
            conf_threshold: 텍스트 블록 탐지 최소 신뢰도 임계값.
            iou_threshold: 중복 박스 제거(NMS)용 IoU 임계값.
            mask_threshold: 픽셀 단위 텍스트 마스크 이진화 임계값 (0.0 ~ 1.0).
            mask_dilation_kernel: LaMa 인페인팅 시 글자 테두리가 남지 않도록 마스크를 확장할 커널 크기 (0이면 미적용).
            device: 'cuda' 또는 'cpu'. None이면 자동으로 GPU 사용 가능 여부를 판별.
            auto_download: 모델 파일이 없을 때 Hugging Face에서 자동 다운로드할지 여부.
        """
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.mask_threshold = mask_threshold
        self.mask_dilation_kernel = mask_dilation_kernel
        self.device = device or get_best_device()

        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else (self.models_dir / CTD_HF_FILENAME)

        if not self.model_path.exists():
            if not auto_download:
                raise FileNotFoundError(
                    f"텍스트 탐지 모델이 존재하지 않습니다: {self.model_path}\n"
                    f"Hugging Face({CTD_HF_REPO_ID})에서 '{CTD_HF_FILENAME}'을 받아 위 경로에 넣어주세요."
                )
            self._download_model()

        self.session = self._create_session()
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

    def _download_model(self) -> None:
        """Hugging Face에서 comic-text-detector.onnx 가중치를 models/ 폴더로 자동 다운로드합니다."""
        print(f"[ComicTextDetector] 모델 파일이 없어 자동 다운로드를 시작합니다...")
        print(f"  - 저장소: https://huggingface.co/{CTD_HF_REPO_ID}")
        print(f"  - 저장 경로: {self.model_path}")
        downloaded_path = hf_hub_download(
            repo_id=CTD_HF_REPO_ID,
            filename=CTD_HF_FILENAME,
            local_dir=str(self.models_dir),
        )
        self.model_path = Path(downloaded_path)
        print(f"[ComicTextDetector] 모델 다운로드 완료: {self.model_path}")

    def _create_session(self) -> ort.InferenceSession:
        """GPU(CUDAExecutionProvider) 우선, 불가 시 CPU로 안전하게 ONNX 세션을 생성합니다."""
        if self.device == "cuda":
            _prepare_onnx_cuda_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        session = ort.InferenceSession(str(self.model_path), providers=providers)
        active_providers = session.get_providers()
        print(f"[ComicTextDetector] ONNX Runtime 활성 Provider: {active_providers}")
        return session

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """
        원본 BGR 이미지를 비율을 유지한 채 `input_size x input_size`로 리사이즈하고
        우측/하단에 패딩(letterbox)을 적용해 NCHW float32 텐서로 변환합니다.

        Returns:
            blob: (1, 3, input_size, input_size) float32 RGB 정규화 텐서
            scale: 원본 대비 리사이즈 비율
            resized_w: 패딩 전 리사이즈된 너비
            resized_h: 패딩 전 리사이즈된 높이
        """
        orig_h, orig_w = image_bgr.shape[:2]
        scale = self.input_size / max(orig_h, orig_w)
        resized_w = max(1, int(round(orig_w * scale)))
        resized_h = max(1, int(round(orig_h * scale)))

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (resized_w, resized_h), interpolation=interpolation)

        # comic-text-detector 표준 letterbox: 좌상단(0, 0) 정렬, 우측/하단만 패딩
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[:resized_h, :resized_w] = resized

        # BGR -> RGB 변환, [0, 1] 정규화, HWC -> NCHW
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)
        return blob, scale, resized_w, resized_h

    @staticmethod
    def _compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """단일 박스 [x1, y1, x2, y2]와 여러 박스 배열 간의 IoU를 계산합니다."""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter_w = np.maximum(0.0, x2 - x1)
        inter_h = np.maximum(0.0, y2 - y1)
        inter_area = inter_w * inter_h

        area_box = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
        area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        union = area_box + area_boxes - inter_area + 1e-6
        return inter_area / union

    def _postprocess_blocks(
        self,
        blk_output: np.ndarray,
        scale: float,
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[List[int], float]]:
        """
        YOLOv5 헤드 출력(`blk`)에서 신뢰도 필터링 + NMS를 수행하고
        원본 이미지 좌표계 `[x1, y1, x2, y2]`로 복원합니다.
        """
        # blk_output 형태: (1, N, 7) -> [cx, cy, w, h, obj_conf, cls0_conf, cls1_conf]
        preds = blk_output[0] if blk_output.ndim == 3 else blk_output
        if preds.size == 0:
            return []

        obj_conf = preds[:, 4]
        cls_conf = np.max(preds[:, 5:], axis=1) if preds.shape[1] > 5 else np.ones_like(obj_conf)
        scores = obj_conf * cls_conf

        keep = scores >= self.conf_threshold
        preds = preds[keep]
        scores = scores[keep]

        if len(preds) == 0:
            return []

        # (cx, cy, w, h) -> (x1, y1, x2, y2) 변환 후 원본 해상도로 스케일 복원
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - w / 2.0) / scale, 0, orig_w)
        y1 = np.clip((cy - h / 2.0) / scale, 0, orig_h)
        x2 = np.clip((cx + w / 2.0) / scale, 0, orig_w)
        y2 = np.clip((cy + h / 2.0) / scale, 0, orig_h)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # 신뢰도 내림차순 정렬 후 NMS(Non-Maximum Suppression) 수행
        order = np.argsort(scores)[::-1]
        selected: List[Tuple[List[int], float]] = []

        while len(order) > 0:
            idx = order[0]
            box = boxes[idx]
            score = float(scores[idx])

            # 너무 작은 노이즈 박스(가로/세로 4px 미만) 제외
            bx1, by1, bx2, by2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
            if (bx2 - bx1) >= 4 and (by2 - by1) >= 4:
                selected.append(([bx1, by1, bx2, by2], score))

            if len(order) == 1:
                break

            rest_order = order[1:]
            ious = self._compute_iou(box, boxes[rest_order])
            order = rest_order[ious < self.iou_threshold]

        return selected

    def _postprocess_mask(
        self,
        seg_output: np.ndarray,
        resized_w: int,
        resized_h: int,
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        """
        UNet 세그멘테이션 헤드 출력(`seg`)에서 패딩을 제거하고
        원본 해상도의 이진 텍스트 마스크(0 또는 255, uint8)를 생성합니다.
        """
        # seg_output 형태: (1, 1, H, W) 또는 (1, H, W)
        mask = np.squeeze(seg_output)
        if mask.ndim == 3:
            mask = mask[0]

        # 모델 출력 해상도 기준으로 실제 이미지 영역(패딩 제외)만 잘라냄
        mask_h, mask_w = mask.shape[:2]
        valid_h = max(1, int(round(resized_h * (mask_h / self.input_size))))
        valid_w = max(1, int(round(resized_w * (mask_w / self.input_size))))
        mask_cropped = mask[:valid_h, :valid_w]

        # 원본 이미지 해상도로 복원 후 이진화 (0 또는 255)
        mask_resized = cv2.resize(mask_cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary_mask = (mask_resized >= self.mask_threshold).astype(np.uint8) * 255

        # 2단계 LaMa 인페인팅 품질 향상을 위해 마스크 경계를 살짝 확장(Dilation)
        if self.mask_dilation_kernel > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.mask_dilation_kernel, self.mask_dilation_kernel),
            )
            binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)

        return binary_mask

    def detect(self, image_bgr: np.ndarray) -> Tuple[List[Tuple[List[int], float]], np.ndarray]:
        """
        이미지에서 텍스트 영역(bbox)과 인페인팅용 텍스트 마스크를 탐지합니다.

        Args:
            image_bgr: OpenCV BGR 형식의 이미지 배열 (H, W, 3)

        Returns:
            detections: [([x1, y1, x2, y2], confidence), ...] 리스트
            text_mask: (H, W) uint8 이진 텍스트 마스크 (0 또는 255)
        """
        orig_h, orig_w = image_bgr.shape[:2]
        blob, scale, resized_w, resized_h = self._preprocess(image_bgr)

        raw_outputs = self.session.run(None, {self.input_name: blob})
        output_map = dict(zip(self.output_names, raw_outputs))

        # 출력 텐서 이름으로 매핑하되, 이름이 다른 ONNX 변환본일 경우 텐서 shape로 자동 판별
        blk_output = output_map.get("blk")
        seg_output = output_map.get("seg")

        if blk_output is None or seg_output is None:
            for tensor in raw_outputs:
                if tensor.ndim == 3 and blk_output is None:
                    blk_output = tensor
                elif tensor.ndim == 4 and tensor.shape[1] == 1 and seg_output is None:
                    seg_output = tensor

        if blk_output is None:
            raise RuntimeError(f"ONNX 모델에서 텍스트 블록(blk) 출력을 찾을 수 없습니다. 출력 목록: {self.output_names}")

        detections = self._postprocess_blocks(blk_output, scale, orig_w, orig_h)

        if seg_output is not None:
            text_mask = self._postprocess_mask(seg_output, resized_w, resized_h, orig_w, orig_h)
        else:
            # 혹시 seg 출력이 없는 모델을 사용할 경우 bbox 기반의 대체 마스크 생성
            text_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for (x1, y1, x2, y2), _ in detections:
                cv2.rectangle(text_mask, (x1, y1), (x2, y2), 255, thickness=-1)

        return detections, text_mask


# ==============================================================================
# 일본 만화 읽기 순서 정렬 (오른쪽 위 → 왼쪽 아래)
# ==============================================================================
def sort_manga_reading_order(
    detections: Sequence[Tuple[List[int], float]],
    img_height: int,
    y_tolerance: Optional[int] = None,
) -> List[Tuple[List[int], float]]:
    """
    일본 만화 읽기 순서(오른쪽 위 → 왼쪽 아래)에 따라 텍스트 박스를 정렬합니다.

    [정렬 알고리즘 설명]
    단순히 (-x2, y1)이나 (y1, -x2)로 정렬하면, 같은 행(컷)에 있는 말풍선들의
    상단 y좌표가 몇 픽셀만 달라도 순서가 뒤바뀌는 문제가 생깁니다.
    이를 해결하기 위해:
    1. 먼저 모든 박스를 상단 y1 기준 오름차순으로 정렬합니다.
    2. y좌표 차이가 `y_tolerance` 이하이거나 수직 영역이 충분히 겹치는 박스들을
       하나의 가로 행(Band)으로 묶습니다.
    3. 각 행(Band) 내부에서는 중심 x좌표(`(x1 + x2) / 2`) 내림차순(오른쪽 → 왼쪽)으로 정렬합니다.
    4. 행(Band)들 자체는 상단에서 하단 순서로 이어 붙입니다.

    Args:
        detections: [([x1, y1, x2, y2], confidence), ...] 리스트
        img_height: 원본 이미지 높이 (기본 y_tolerance 자동 계산용)
        y_tolerance: 같은 행으로 간주할 y1 허용 오차(픽셀). None이면 이미지 높이의 5% (최소 40px).

    Returns:
        읽기 순서대로 정렬된 detections 리스트
    """
    if not detections:
        return []

    tol = y_tolerance if y_tolerance is not None else max(40, int(img_height * 0.05))

    # 1단계: 상단 y1 오름차순(동률이면 오른쪽 x2 내림차순)으로 1차 정렬
    sorted_by_top = sorted(
        detections,
        key=lambda item: (item[0][1], -item[0][2]),
    )

    # 2단계: y축 허용 오차 및 수직 겹침을 고려해 가로 행(band) 단위로 그룹화
    bands: List[List[Tuple[List[int], float]]] = []
    for item in sorted_by_top:
        bbox = item[0]
        y1, y2 = bbox[1], bbox[3]
        box_h = max(1, y2 - y1)

        if not bands:
            bands.append([item])
            continue

        current_band = bands[-1]
        band_min_y1 = min(b[0][1] for b in current_band)
        band_max_y2 = max(b[0][3] for b in current_band)

        # 같은 행 판정 조건:
        # (a) 현재 행의 최상단 y1과의 차이가 허용 오차(tol) 이내이거나
        # (b) 현재 박스 높이의 50% 이상이 현재 행의 수직 범위와 겹치는 경우
        overlap_h = max(0, min(y2, band_max_y2) - max(y1, band_min_y1))
        overlap_ratio = overlap_h / box_h

        if (y1 - band_min_y1) <= tol or overlap_ratio >= 0.5:
            current_band.append(item)
        else:
            bands.append([item])

    # 3단계: 각 행 내부를 오른쪽 → 왼쪽(중심 x좌표 내림차순)으로 정렬
    ordered: List[Tuple[List[int], float]] = []
    for band in bands:
        band.sort(key=lambda item: -((item[0][0] + item[0][2]) / 2.0))
        ordered.extend(band)

    return ordered


# ==============================================================================
# 디버그 시각화 유틸리티
# ==============================================================================
def draw_debug_boxes(
    image_bgr: np.ndarray,
    blocks: Sequence[TextBlock],
) -> np.ndarray:
    """
    원본 이미지 위에 빨간색 바운딩 박스와 읽기 순서 번호(1, 2, 3...)를 그려 반환합니다.
    """
    debug_img = image_bgr.copy()
    img_h, img_w = debug_img.shape[:2]

    # 이미지 해상도에 비례해 선 두께와 글꼴 크기를 자동 조절
    thickness = max(2, int(round(min(img_h, img_w) / 450)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, min(img_h, img_w) / 1100.0)
    font_thickness = max(2, thickness)

    red = (0, 0, 255)      # BGR 기준 빨간색
    white = (255, 255, 255)

    for block in blocks:
        x1, y1, x2, y2 = block.bbox
        # 빨간색 사각형 박스 그리기
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), red, thickness)

        # 번호 라벨 배경 배지 + 흰색 숫자 텍스트 그리기
        label = str(block.id)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        pad = 4

        # 배지가 이미지 상단 밖으로 잘리지 않도록 위치 보정
        badge_x1 = max(0, x1)
        badge_y1 = y1 - text_h - pad * 2
        if badge_y1 < 0:
            badge_y1 = y1
        badge_x2 = min(img_w - 1, badge_x1 + text_w + pad * 2)
        badge_y2 = min(img_h - 1, badge_y1 + text_h + pad * 2)

        cv2.rectangle(debug_img, (badge_x1, badge_y1), (badge_x2, badge_y2), red, thickness=-1)
        text_org = (badge_x1 + pad, badge_y2 - pad)
        cv2.putText(
            debug_img,
            label,
            text_org,
            font,
            font_scale,
            white,
            font_thickness,
            cv2.LINE_AA,
        )

    return debug_img


# ==============================================================================
# 통합 1단계 파이프라인: 탐지 + 정렬 + 일본어 OCR
# ==============================================================================
class MangaOCRPipeline:
    """
    텍스트 영역 탐지(`ComicTextDetector`)와 일본어 OCR(`MangaOcr`)을 통합한 파이프라인 클래스.

    웹 앱(app.py)이나 배치 처리 시 모델을 메모리에 1회만 로드하고
    `process_image()`를 반복 호출할 수 있도록 설계했습니다.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.5,
        mask_dilation_kernel: int = 5,
        force_cpu: bool = False,
    ) -> None:
        self.device = get_best_device(force_cpu=force_cpu)
        print(f"[MangaOCRPipeline] 실행 디바이스: {self.device.upper()}")
        if self.device == "cuda":
            print(f"[MangaOCRPipeline] 인식된 GPU: {torch.cuda.get_device_name(0)}")

        # 1) 텍스트 영역 & 마스크 탐지기 초기화
        self.detector = ComicTextDetector(
            model_path=model_path,
            models_dir=models_dir,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            mask_threshold=mask_threshold,
            mask_dilation_kernel=mask_dilation_kernel,
            device=self.device,
        )

        # 2) 일본어 세로쓰기/가로쓰기 전용 OCR(manga-ocr) 초기화
        #    (최초 실행 시 Hugging Face 캐시 폴더에 가중치가 자동 다운로드됩니다)
        print("[MangaOCRPipeline] manga-ocr 모델을 로드하는 중...")
        self.ocr = MangaOcr(force_cpu=(self.device == "cpu"))
        print("[MangaOCRPipeline] 모든 모델 로드 완료!")

    def process_image(
        self,
        image_path: str | Path,
        output_dir: str | Path = DEFAULT_OUTPUTS_DIR,
        save_outputs: bool = True,
        crop_padding: int = 4,
        y_tolerance: Optional[int] = None,
    ) -> OCRPipelineResult:
        """
        단일 만화 이미지에 대해 텍스트 탐지 → 읽기 순서 정렬 → 일본어 OCR을 수행합니다.

        Args:
            image_path: 입력 만화 이미지 경로 (예: `samples/test.png`)
            output_dir: 결과 파일(`ocr_result.json`, `debug_boxes.png`, `text_mask.png`) 저장 폴더
            save_outputs: 결과 파일들을 디스크에 저장할지 여부
            crop_padding: OCR 정확도를 높이기 위해 크롭 시 박스 사방에 추가할 여유 픽셀
            y_tolerance: 읽기 순서 정렬 시 같은 행으로 묶을 y축 허용 오차 (None이면 자동)

        Returns:
            OCRPipelineResult: 블록 목록(id, bbox, text, confidence) 및 인페인팅용 text_mask 포함
        """
        image_path = Path(image_path)
        image_bgr = _imread_unicode(image_path)
        img_h, img_w = image_bgr.shape[:2]

        # Step A: 텍스트 영역(bbox) 및 인페인팅용 텍스트 마스크 탐지
        raw_detections, text_mask = self.detector.detect(image_bgr)

        # Step B: 일본 만화 읽기 순서(오른쪽 위 → 왼쪽 아래)로 박스 정렬
        sorted_detections = sort_manga_reading_order(
            raw_detections,
            img_height=img_h,
            y_tolerance=y_tolerance,
        )

        # Step C: 정렬된 각 박스를 크롭하여 manga-ocr로 일본어 원문 추출
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        blocks: List[TextBlock] = []

        for idx, (bbox, conf) in enumerate(sorted_detections, start=1):
            x1, y1, x2, y2 = bbox
            # 글자 획이 가장자리에서 잘리지 않도록 약간의 여백(padding)을 두고 크롭
            cx1 = max(0, x1 - crop_padding)
            cy1 = max(0, y1 - crop_padding)
            cx2 = min(img_w, x2 + crop_padding)
            cy2 = min(img_h, y2 + crop_padding)

            crop_rgb = image_rgb[cy1:cy2, cx1:cx2]
            if crop_rgb.size == 0:
                extracted_text = ""
            else:
                pil_crop = Image.fromarray(crop_rgb)
                extracted_text = self.ocr(pil_crop).strip()

            blocks.append(
                TextBlock(
                    id=idx,
                    bbox=[x1, y1, x2, y2],
                    text=extracted_text,
                    confidence=conf,
                )
            )

        result = OCRPipelineResult(
            image_path=str(image_path),
            image_width=img_w,
            image_height=img_h,
            blocks=blocks,
            text_mask=text_mask,
        )

        # Step D: 결과 파일 저장 (JSON, 디버그 박스 이미지, 인페인팅용 마스크 이미지)
        if save_outputs:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            json_path = out_dir / "ocr_result.json"
            debug_path = out_dir / "debug_boxes.png"
            mask_path = out_dir / "text_mask.png"

            result.json_path = str(json_path)
            result.debug_image_path = str(debug_path)
            result.mask_image_path = str(mask_path)

            # 1) ocr_result.json 저장
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result.to_json_dict(), f, ensure_ascii=False, indent=2)

            # 2) debug_boxes.png 저장 (빨간 박스 + 읽기 순서 번호)
            debug_img = draw_debug_boxes(image_bgr, blocks)
            _imwrite_unicode(debug_path, debug_img)

            # 3) text_mask.png 저장 (추후 2단계 LaMa 인페인팅 입력 확인용)
            _imwrite_unicode(mask_path, text_mask)

        return result


# ==============================================================================
# 간편 호출 함수 (외부 모듈에서 빠르게 1회성 호출할 때 사용)
# ==============================================================================
def run_ocr_pipeline(
    image_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    force_cpu: bool = False,
) -> OCRPipelineResult:
    """단일 이미지에 대해 1단계 OCR 파이프라인을 한 번에 실행합니다."""
    pipeline = MangaOCRPipeline(force_cpu=force_cpu)
    return pipeline.process_image(image_path=image_path, output_dir=output_dir)


# ==============================================================================
# 단독 실행 테스트용 CLI 엔트리포인트 (`python modules/ocr_module.py`)
# ==============================================================================
def _find_default_sample_image() -> Path:
    """samples/test.png를 우선 찾고, 없으면 samples/ 내 첫 번째 이미지 파일을 반환합니다."""
    default_target = DEFAULT_SAMPLES_DIR / "test.png"
    if default_target.exists():
        return default_target

    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    if DEFAULT_SAMPLES_DIR.exists():
        for file in sorted(DEFAULT_SAMPLES_DIR.iterdir()):
            if file.is_file() and file.suffix.lower() in valid_exts:
                return file

    return default_target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1단계: 일본어 만화 텍스트 영역 탐지 및 OCR 추출 테스트 스크립트"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="입력 만화 이미지 경로 (기본값: samples/test.png 또는 samples/ 내 첫 번째 이미지)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR),
        help="결과 저장 폴더 경로 (기본값: outputs/)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="텍스트 영역 탐지 최소 신뢰도 임계값 (기본값: 0.4)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="GPU 대신 CPU로 강제 실행할 때 사용",
    )
    args = parser.parse_args()

    image_path = Path(args.image) if args.image else _find_default_sample_image()
    if not image_path.exists():
        print(f"[오류] 테스트 이미지가 없습니다: {image_path}")
        print(f"       '{DEFAULT_SAMPLES_DIR}' 폴더에 일본어 만화 이미지(예: test.png)를 넣은 뒤 다시 실행해주세요.")
        print("       또는 직접 경로를 지정할 수 있습니다: python modules/ocr_module.py --image samples/your_manga.jpg")
        sys.exit(1)

    print(f"[실행] 입력 이미지: {image_path}")
    pipeline = MangaOCRPipeline(conf_threshold=args.conf, force_cpu=args.cpu)
    result = pipeline.process_image(image_path=image_path, output_dir=args.output)

    print("\n================ [OCR 추출 결과] ================")
    print(f"총 탐지된 텍스트 영역 수: {len(result.blocks)}개")
    for block in result.blocks:
        print(f"  [{block.id:02d}] bbox={block.bbox} (conf={block.confidence:.2f}) -> {block.text}")

    print("\n================ [저장된 출력 파일] ================")
    print(f"  - JSON 결과   : {result.json_path}")
    print(f"  - 디버그 박스 : {result.debug_image_path}")
    print(f"  - 텍스트 마스크: {result.mask_image_path}  (2단계 LaMa 인페인팅용)")


if __name__ == "__main__":
    main()
