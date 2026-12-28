"""
1단계 핵심 모듈: 만화 말풍선·텍스트 탐지(ogkalu/comic-text-and-bubble-detector, RT-DETR-v2)
+ 말풍선-대사 매칭(typeset_box 계산) + 읽기 순서 정렬 + 일본어 OCR(manga-ocr)

[핵심 설계 포인트]
1. HuggingFace 만화 전용 AI 모델 `ogkalu/comic-text-and-bubble-detector` (RT-DETR-v2)를
   PyTorch CUDA(GPU)에 로드해 3가지 클래스를 동시에 탐지합니다:
   - 0: `bubble` (말풍선 외곽)
   - 1: `text_bubble` (말풍선 내부 대사 영역 — 쌍둥이 말풍선도 AI가 직접 분리 탐지)
   - 2: `text_free` (말풍선 밖 효과음/나레이션)
2. 복잡한 OpenCV X축 투영/검은 선 분리 규칙 없이, 탐지된 `bubble`과 `text_bubble`을 매칭해
   각 대사의 최적 식자 영역(`typeset_box`)을 깔끔하게 결정합니다:
   - 단일 말풍선(bubble 1개 ↔ text_bubble 1개): bubble 안쪽 상하좌우 15% 여백 영역 사용
   - 쌍둥이 말풍선(bubble 1개 ↔ text_bubble 2개 이상): 이웃 text_bubble과 충돌하지 않게 분리 배치
   - 말풍선 밖 텍스트(text_free): 원본 좌표 그대로 사용 (외곽선 식자)
3. `outputs/debug_boxes.png`에 `bubble`(파란색), `text_bubble`(빨간색+번호), `text_free`(노란색)를
   함께 시각화합니다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from manga_ocr import MangaOcr
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection


# ==============================================================================
# 기본 경로 및 모델 상수
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_writable_data_root() -> Path:
    """
    `PROJECT_ROOT`에 쓰기 권한이 있으면 그대로 사용하고,
    `C:\\Program Files\\NAZUNA` 같은 읽기 전용 경로에 설치된 경우
    `%LOCALAPPDATA%\\NAZUNA`를 사용자 데이터 루트로 자동 반환합니다.
    """
    try:
        test_dir = PROJECT_ROOT / "outputs"
        test_dir.mkdir(parents=True, exist_ok=True)
        probe = test_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return PROJECT_ROOT
    except Exception:
        base = Path(os.getenv("LOCALAPPDATA") or Path.home()) / "NAZUNA"
        base.mkdir(parents=True, exist_ok=True)
        return base


DATA_ROOT = _resolve_writable_data_root()
DEFAULT_MODELS_DIR = DATA_ROOT / "models"
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "samples"
DEFAULT_OUTPUTS_DIR = DATA_ROOT / "outputs"

# Hugging Face 만화 전용 RT-DETR-v2 말풍선/텍스트 탐지 모델
RTDETR_MODEL_ID = "ogkalu/comic-text-and-bubble-detector"

LABEL_BUBBLE = "bubble"            # class 0
LABEL_TEXT_BUBBLE = "text_bubble"  # class 1
LABEL_TEXT_FREE = "text_free"      # class 2


# ==============================================================================
# 데이터 구조 정의 (2단계 인페인팅/번역 및 3단계 식자 표준 인터페이스)
# ==============================================================================
@dataclass
class TextBlock:
    """탐지 및 OCR이 완료된 단일 텍스트 블록 정보."""

    id: int                          # 일본 만화 읽기 순서 기준 번호 (1부터 시작)
    bbox: List[int]                  # [x1, y1, x2, y2] 원본 탐지 영역 (OCR & 인페인팅 기준)
    text: str                        # manga-ocr로 추출된 일본어 원문
    confidence: float                # 탐지 신뢰도 (0.0 ~ 1.0)
    typeset_box: List[int] = field(default_factory=list)  # 3단계 식자용 안전 영역 [x1, y1, x2, y2]
    label: str = LABEL_TEXT_BUBBLE   # "text_bubble" 또는 "text_free"
    margin_type: Optional[str] = None  # 4방향 외곽 여백 문구 ("header"|"footer"|"left"|"right"|None)

    def __post_init__(self) -> None:
        if not self.typeset_box:
            self.typeset_box = list(self.bbox)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["confidence"] = round(float(self.confidence), 4)
        return data


@dataclass
class OCRPipelineResult:
    """1단계 OCR 파이프라인 전체 실행 결과."""

    image_path: str
    image_width: int
    image_height: int
    blocks: List[TextBlock]
    text_mask: np.ndarray                      # (H, W) uint8 이진 마스크 (0=배경, 255=글씨)
    bubbles: List[List[int]] = field(default_factory=list)     # 디버그 시각화용 bubble(class 0) 목록
    text_frees: List[List[int]] = field(default_factory=list)  # 디버그 시각화용 text_free(class 2) 목록
    json_path: Optional[str] = None
    debug_image_path: Optional[str] = None
    mask_image_path: Optional[str] = None

    def to_json_dict(self) -> dict:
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


def get_best_device(force_cpu: bool = False) -> str:
    """CUDA GPU 사용 가능 여부를 안전하게 확인해 'cuda' 또는 'cpu'를 반환합니다."""
    if force_cpu:
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception as exc:
        print(f"[Device] CUDA 확인 중 오류 발생 → CPU 모드로 자동 전환: {exc}", flush=True)
    return "cpu"


# ==============================================================================
# 만화 전용 AI 탐지기: ogkalu/comic-text-and-bubble-detector (RT-DETR-v2)
# ==============================================================================
class ComicTextDetector:
    """
    Hugging Face `ogkalu/comic-text-and-bubble-detector` (RT-DETR-v2) 래퍼 클래스.

    PyTorch CUDA(GPU)에서 동작하며 3가지 클래스를 분리해 반환합니다:
    - `bubble` (class 0): 말풍선 외곽 영역
    - `text_bubble` (class 1): 말풍선 내부 대사 영역
    - `text_free` (class 2): 말풍선 밖 효과음/나레이션 영역
    """

    def __init__(
        self,
        model_id: str = RTDETR_MODEL_ID,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device or get_best_device()

        print(
            f"[ComicTextDetector] RT-DETR-v2 모델 로드 중... ({self.model_id}, device={self.device.upper()})\n"
            "  ※ 최초 실행 시 AI 모델 파일을 자동 다운로드하며, 네트워크 환경에 따라 1~3분 소요될 수 있습니다.",
            flush=True,
        )
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(self.model_id)
        try:
            self.model.to(self.device)
        except Exception as exc:
            if self.device != "cpu":
                print(
                    f"[ComicTextDetector] CUDA 이동 실패({exc}) → CPU 모드로 자동 전환합니다.",
                    flush=True,
                )
                self.device = "cpu"
                self.model.to("cpu")
            else:
                raise
        self.model.eval()
        self.id2label: Dict[int, str] = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        print(f"[ComicTextDetector] 로드 완료! 클래스={self.id2label}", flush=True)

    @staticmethod
    def _nms_class_boxes(
        boxes_with_scores: List[Tuple[List[int], float]],
        iou_threshold: float,
    ) -> List[Tuple[List[int], float]]:
        """동일 클래스 내 중복 박스를 IoU 기준 NMS로 제거합니다."""
        if len(boxes_with_scores) <= 1:
            return boxes_with_scores

        sorted_items = sorted(boxes_with_scores, key=lambda x: x[1], reverse=True)
        kept: List[Tuple[List[int], float]] = []

        for box, score in sorted_items:
            bx1, by1, bx2, by2 = box
            b_area = max(1, (bx2 - bx1) * (by2 - by1))
            is_dup = False

            for kbox, _ in kept:
                kx1, ky1, kx2, ky2 = kbox
                ix1, iy1 = max(bx1, kx1), max(by1, ky1)
                ix2, iy2 = min(bx2, kx2), min(by2, ky2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
                iou = inter / (b_area + k_area - inter + 1e-6)
                if iou >= iou_threshold:
                    is_dup = True
                    break

            if not is_dup:
                kept.append((box, score))
        return kept

    def detect(
        self,
        image_bgr: np.ndarray,
    ) -> Dict[str, List[Tuple[List[int], float]]]:
        """
        이미지에서 `bubble`, `text_bubble`, `text_free` 3개 클래스 박스를 탐지합니다.

        Returns:
            {
                "bubble": [([x1, y1, x2, y2], score), ...],
                "text_bubble": [([x1, y1, x2, y2], score), ...],
                "text_free": [([x1, y1, x2, y2], score), ...],
            }
        """
        orig_h, orig_w = image_bgr.shape[:2]
        pil_rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

        inputs = self.processor(images=pil_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([[orig_h, orig_w]], device=self.device)
        parsed = self.processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=self.conf_threshold,
        )[0]

        grouped: Dict[str, List[Tuple[List[int], float]]] = {
            LABEL_BUBBLE: [],
            LABEL_TEXT_BUBBLE: [],
            LABEL_TEXT_FREE: [],
        }

        scores = parsed["scores"].detach().cpu().tolist()
        labels = parsed["labels"].detach().cpu().tolist()
        boxes = parsed["boxes"].detach().cpu().tolist()

        for score, label_id, raw_box in zip(scores, labels, boxes):
            x1 = max(0, min(orig_w, int(round(raw_box[0]))))
            y1 = max(0, min(orig_h, int(round(raw_box[1]))))
            x2 = max(0, min(orig_w, int(round(raw_box[2]))))
            y2 = max(0, min(orig_h, int(round(raw_box[3]))))
            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue

            label_name = self.id2label.get(int(label_id), LABEL_TEXT_BUBBLE)
            if label_name in grouped:
                grouped[label_name].append(([x1, y1, x2, y2], float(score)))

        for key in grouped:
            grouped[key] = self._nms_class_boxes(grouped[key], iou_threshold=self.iou_threshold)

        return grouped


# ==============================================================================
# 말풍선(bubble) ↔ 대사(text_bubble) 매칭 및 식자 영역(typeset_box) 계산
# ==============================================================================
def _box_intersection_area(a: Sequence[int], b: Sequence[int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def compute_typeset_boxes(
    bubbles: Sequence[Tuple[List[int], float]],
    text_bubbles: Sequence[Tuple[List[int], float]],
    text_frees: Sequence[Tuple[List[int], float]],
    img_w: int,
    img_h: int,
    include_text_free: bool = False,
    bubble_margin_ratio: float = 0.15,
) -> List[Dict[str, object]]:
    """
    탐지된 `text_bubble`을 자신을 감싸는 `bubble`과 매칭해 식자용 안전 영역(`typeset_box`)을 결정합니다.

    - a. 하나의 `bubble` 안에 `text_bubble`이 1개만 있는 경우:
         `bubble` 안쪽으로 상하좌우 15% 여백을 뺀 영역을 `typeset_box`로 사용
         (단, 원본 `text_bubble`보다 작아지지 않도록 보정).
    - b. 하나의 `bubble` 안에 `text_bubble`이 2개 이상(쌍둥이 말풍선)인 경우:
         각 `text_bubble` 좌표를 기준으로 삼되, 이웃 `text_bubble`과 충돌하지 않는 선에서만
         살짝 여백을 주어 서로 겹치지 않게 분리 배치.
    - c. `text_free`(말풍선 밖)인 경우:
         원본 `text_free` 좌표를 그대로 사용.
    """
    # 1) 각 text_bubble이 어느 bubble 안에 속하는지 매칭
    bubble_to_text_indices: Dict[int, List[int]] = {}
    unmatched_text_indices: List[int] = []

    for t_idx, (tbox, _) in enumerate(text_bubbles):
        t_area = max(1, (tbox[2] - tbox[0]) * (tbox[3] - tbox[1]))
        best_b_idx: Optional[int] = None
        best_b_area = float("inf")

        for b_idx, (bbox, _) in enumerate(bubbles):
            inter = _box_intersection_area(tbox, bbox)
            contain_ratio = inter / t_area
            if contain_ratio >= 0.45:
                b_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                # 중첩된 bubble이 있으면 대사를 가장 타이트하게 감싸는 작은 bubble 선택
                if b_area < best_b_area:
                    best_b_area = b_area
                    best_b_idx = b_idx

        if best_b_idx is not None:
            bubble_to_text_indices.setdefault(best_b_idx, []).append(t_idx)
        else:
            unmatched_text_indices.append(t_idx)

    items: List[Dict[str, object]] = []

    # 2) 매칭된 bubble 그룹별 typeset_box 계산
    for b_idx, t_indices in bubble_to_text_indices.items():
        bx1, by1, bx2, by2 = bubbles[b_idx][0]
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)

        if len(t_indices) == 1:
            # Case (a): 단일 말풍선 -> bubble 안쪽 상하좌우 15% 여백 영역 사용
            t_idx = t_indices[0]
            tbox, tconf = text_bubbles[t_idx]
            tx1, ty1, tx2, ty2 = tbox

            mx = int(round(bw * bubble_margin_ratio))
            my = int(round(bh * bubble_margin_ratio))
            inner_x1 = bx1 + mx
            inner_y1 = by1 + my
            inner_x2 = bx2 - mx
            inner_y2 = by2 - my

            # 원본 text_bubble보다 작아지지 않도록 보정 (bubble 경계 내부 유지)
            ts_x1 = max(bx1 + 4, min(inner_x1, tx1))
            ts_y1 = max(by1 + 4, min(inner_y1, ty1))
            ts_x2 = min(bx2 - 4, max(inner_x2, tx2))
            ts_y2 = min(by2 - 4, max(inner_y2, ty2))

            if ts_x2 <= ts_x1 or ts_y2 <= ts_y1:
                ts_box = list(tbox)
            else:
                ts_box = [ts_x1, ts_y1, ts_x2, ts_y2]

            items.append(
                {
                    "bbox": list(tbox),
                    "typeset_box": ts_box,
                    "confidence": tconf,
                    "label": LABEL_TEXT_BUBBLE,
                }
            )
        else:
            # Case (b): 쌍둥이 말풍선(1개 bubble 안 2개 이상 text_bubble)
            # 각 text_bubble을 기준으로 이웃과 충돌하지 않는 선에서만 소폭 여백 확보
            group_boxes = [text_bubbles[i][0] for i in t_indices]
            for local_i, t_idx in enumerate(t_indices):
                tbox, tconf = text_bubbles[t_idx]
                tx1, ty1, tx2, ty2 = tbox
                tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)
                cur_cx = (tx1 + tx2) * 0.5
                cur_cy = (ty1 + ty2) * 0.5

                # 기본 확장 목표: 좌우/상하 10% 여유 (bubble 안쪽 8% 경계 이내)
                pad_x = max(6, int(round(tw * 0.12)))
                pad_y = max(4, int(round(th * 0.08)))
                cand_x1 = max(bx1 + int(bw * 0.08), tx1 - pad_x)
                cand_y1 = max(by1 + int(bh * 0.08), ty1 - pad_y)
                cand_x2 = min(bx2 - int(bw * 0.08), tx2 + pad_x)
                cand_y2 = min(by2 - int(bh * 0.08), ty2 + pad_y)

                # 이웃 text_bubble과의 중간 지점을 넘지 않도록 클램핑
                for other_i, obox in enumerate(group_boxes):
                    if other_i == local_i:
                        continue
                    ox1, oy1, ox2, oy2 = obox
                    other_cx = (ox1 + ox2) * 0.5
                    other_cy = (oy1 + oy2) * 0.5

                    # 세로로 겹치면 가로 충돌 방지
                    if min(ty2, oy2) > max(ty1, oy1):
                        if other_cx < cur_cx and ox2 <= tx1 + 6:
                            cand_x1 = max(cand_x1, int(round((ox2 + tx1) * 0.5)) + 3)
                        elif other_cx > cur_cx and ox1 >= tx2 - 6:
                            cand_x2 = min(cand_x2, int(round((tx2 + ox1) * 0.5)) - 3)

                    # 가로로 겹치면 세로 충돌 방지
                    if min(tx2, ox2) > max(tx1, ox1):
                        if other_cy < cur_cy and oy2 <= ty1 + 6:
                            cand_y1 = max(cand_y1, int(round((oy2 + ty1) * 0.5)) + 3)
                        elif other_cy > cur_cy and oy1 >= ty2 - 6:
                            cand_y2 = min(cand_y2, int(round((ty2 + oy1) * 0.5)) - 3)

                ts_box = [
                    max(0, min(cand_x1, tx1)),
                    max(0, min(cand_y1, ty1)),
                    min(img_w, max(cand_x2, tx2)),
                    min(img_h, max(cand_y2, ty2)),
                ]
                items.append(
                    {
                        "bbox": list(tbox),
                        "typeset_box": ts_box,
                        "confidence": tconf,
                        "label": LABEL_TEXT_BUBBLE,
                    }
                )

    # 3) bubble과 매칭되지 않은 단독 text_bubble 처리
    for t_idx in unmatched_text_indices:
        tbox, tconf = text_bubbles[t_idx]
        items.append(
            {
                "bbox": list(tbox),
                "typeset_box": list(tbox),
                "confidence": tconf,
                "label": LABEL_TEXT_BUBBLE,
            }
        )

    # 4) Case (c): 말풍선 밖 텍스트(text_free) — 사용자가 옵션을 켠 경우에만 포함
    if include_text_free:
        for fbox, fconf in text_frees:
            items.append(
                {
                    "bbox": list(fbox),
                    "typeset_box": list(fbox),
                    "confidence": fconf,
                    "label": LABEL_TEXT_FREE,
                }
            )

    return items


# ==============================================================================
# 인페인팅용 텍스트 픽셀 마스크 생성 (어두운/밝은 글씨 픽셀 추출 + Dilation)
# ==============================================================================
def build_inpainting_text_mask(
    image_bgr: np.ndarray,
    blocks: Sequence[TextBlock],
    dilation_kernel: int = 7,
) -> np.ndarray:
    """
    탐지된 `text_bubble` / `text_free` 영역 내부에서 실제 글씨 픽셀만 임계값으로 추출하고
    살짝 확장(dilation)해 `LaMa` 인페인팅용 이진 마스크(0/255)를 생성합니다.
    """
    img_h, img_w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for blk in blocks:
        x1, y1, x2, y2 = blk.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        roi = gray[y1:y2, x1:x2]
        mean_luma = float(np.mean(roi))

        if blk.label == LABEL_TEXT_BUBBLE and mean_luma >= 150.0:
            # 밝은 말풍선 내부의 어두운 일본어 글씨 픽셀 추출
            _, local_mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # Otsu 임계값이 너무 높게 잡히는 경우 방지
            dark_guard = (roi < 200).astype(np.uint8) * 255
            local_mask = cv2.bitwise_and(local_mask, dark_guard)
        elif blk.label == LABEL_TEXT_BUBBLE and mean_luma < 90.0:
            # 검은 말풍선 내부의 흰색 글씨 픽셀 추출
            _, local_mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bright_guard = (roi > 80).astype(np.uint8) * 255
            local_mask = cv2.bitwise_and(local_mask, bright_guard)
        else:
            # 말풍선 밖(text_free) 또는 복잡한 배경: 영역 전체를 마스크로 지정해 LaMa에 위임
            local_mask = np.full(roi.shape, 255, dtype=np.uint8)

        # 혹시 추출된 픽셀이 너무 적으면 박스 내부 전체를 안전하게 마스킹
        if np.count_nonzero(local_mask) < 16:
            local_mask = np.full(roi.shape, 255, dtype=np.uint8)

        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], local_mask)

    if dilation_kernel > 1:
        k = dilation_kernel if dilation_kernel % 2 == 1 else dilation_kernel + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


# ==============================================================================
# 일본 만화 읽기 순서 정렬 (오른쪽 위 → 왼쪽 아래)
# ==============================================================================
def sort_manga_reading_order(
    items: Sequence[Dict[str, object]],
    img_height: int,
    y_tolerance: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    일본 만화 읽기 순서(오른쪽 위 → 왼쪽 아래)로 텍스트 항목을 정렬합니다.
    """
    if not items:
        return []

    tol = y_tolerance if y_tolerance is not None else max(40, int(img_height * 0.05))

    def _get_bbox(it: object) -> List[int]:
        if isinstance(it, dict):
            return it["bbox"]  # type: ignore[return-value]
        return it[0]  # type: ignore[index, return-value]

    sorted_by_top = sorted(items, key=lambda it: (_get_bbox(it)[1], -_get_bbox(it)[2]))

    bands: List[List[object]] = []
    for item in sorted_by_top:
        bbox = _get_bbox(item)
        y1, y2 = bbox[1], bbox[3]
        box_h = max(1, y2 - y1)

        if not bands:
            bands.append([item])
            continue

        current_band = bands[-1]
        band_min_y1 = min(_get_bbox(b)[1] for b in current_band)
        band_max_y2 = max(_get_bbox(b)[3] for b in current_band)

        overlap_h = max(0, min(y2, band_max_y2) - max(y1, band_min_y1))
        overlap_ratio = overlap_h / box_h

        if (y1 - band_min_y1) <= tol or overlap_ratio >= 0.5:
            current_band.append(item)
        else:
            bands.append([item])

    ordered: List[Dict[str, object]] = []
    for band in bands:
        band.sort(key=lambda it: -((_get_bbox(it)[0] + _get_bbox(it)[2]) / 2.0))
        ordered.extend(band)  # type: ignore[arg-type]

    return ordered


# ==============================================================================
# 오탐지 · 극소형 박스 · 단순 기호 · text_free 독백/나레이션 스마트 필터링
# ==============================================================================
_PUNCT_ONLY_RE = re.compile(r"^[\s\.\,\!\?！？…・ー〜～―—\-_~'\"「」『』\(\)\[\]\{\}:;]+$")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_TEXT_FREE_STRIP_PUNCT_RE = re.compile(r"[\s。？！…!?.,・ー〜～―—\-_~'\"「」『』\(\)\[\]\{\}:;]+")

TEXT_FREE_MODE_EXCLUDE = "exclude"
TEXT_FREE_MODE_SMART = "smart"
TEXT_FREE_MODE_ALL = "all"


def classify_margin_type(
    bbox: Sequence[int],
    img_w: int,
    img_h: int,
    label: Optional[str] = None,
) -> Optional[str]:
    """
    `text_free`/`text_bubble` 구분 없이 위치와 가로·세로 비율만으로 만화 컷 외곽 4방향 여백 문구를
    `header`(상단), `footer`(하단), `left`(좌측), `right`(우측)으로 확실하게 판별합니다.
    """
    if img_w <= 0 or img_h <= 0 or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    is_footer = (y2 >= img_h * 0.90) and (bw >= img_w * 0.40 or bw > bh * 3.0)
    is_header = (y1 <= img_h * 0.10) and (bw >= img_w * 0.40 or bw > bh * 3.0)
    is_left = (x1 <= img_w * 0.08) and (bh > bw * 2.0)
    is_right = (x2 >= img_w * 0.92) and (bh > bw * 2.0)

    if is_footer:
        return "footer"
    if is_header:
        return "header"
    if is_left:
        return "left"
    if is_right:
        return "right"
    return None


def is_monologue_or_narration(text: str) -> bool:
    """
    `text_free`로 탐지된 텍스트가 손글씨 효과음이 아닌 정식 독백/나레이션인지 판별합니다.
    - 조건 a: OCR 결과에 한자([\u4E00-\u9FFF])가 1글자 이상 포함된 경우 -> True
    - 조건 b: 문장부호(。, ？, ！, … 등)를 제외한 글자 수가 6글자 이상이면서
              가타카나 위주 효과음이 아닌 경우 -> True
    - 그 외 짧은 의성어(キュ, ぬ〜ん, トゥルトゥ 등)나 가타카나 위주 효과음 -> False
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _KANJI_RE.search(cleaned):
        return True
    core = _TEXT_FREE_STRIP_PUNCT_RE.sub("", cleaned)
    if len(core) < 6:
        return False
    katakana_count = sum(1 for ch in core if "\u30A0" <= ch <= "\u30FF")
    if katakana_count / len(core) >= 0.8:
        return False
    return True


def _normalize_text_free_mode(text_free_mode: Optional[str], include_text_free: bool) -> str:
    """레거시 bool 인자(`include_text_free`)와 신규 3단계 모드(`exclude`/`smart`/`all`)를 통합 정규화합니다."""
    if text_free_mode is not None:
        m = str(text_free_mode).strip().lower()
        if m in (TEXT_FREE_MODE_EXCLUDE, "제외", "off", "false", "none"):
            return TEXT_FREE_MODE_EXCLUDE
        if m in (TEXT_FREE_MODE_ALL, "전체 포함", "전체", "on", "true"):
            return TEXT_FREE_MODE_ALL
        return TEXT_FREE_MODE_SMART
    return TEXT_FREE_MODE_ALL if include_text_free else TEXT_FREE_MODE_EXCLUDE


def _should_filter_block(
    bbox: Sequence[int],
    text: str,
    img_h: int,
    skip_small: bool = True,
    min_height_ratio: float = 0.012,
    skip_punct_only: bool = False,
) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if skip_punct_only and _PUNCT_ONLY_RE.match(cleaned):
        return True

    if skip_small:
        bw = max(1, int(bbox[2]) - int(bbox[0]))
        bh = max(1, int(bbox[3]) - int(bbox[1]))
        min_px = img_h * max(0.0, float(min_height_ratio))
        if min_px > 0 and bh < min_px and bw < min_px:
            return True
    return False


# ==============================================================================
# 디버그 시각화 유틸리티 (bubble=파란색, text_bubble=빨간색+번호, text_free=노란색)
# ==============================================================================
def draw_debug_boxes(
    image_bgr: np.ndarray,
    blocks: Sequence[TextBlock],
    bubbles: Optional[Sequence[Sequence[int]]] = None,
    text_frees: Optional[Sequence[Sequence[int]]] = None,
) -> np.ndarray:
    """
    원본 이미지 위에 3가지 클래스를 색상별로 구분해 디버그 이미지를 생성합니다:
    - `bubble` (말풍선 외곽): 파란색 (Blue)
    - `text_bubble` (말풍선 내부 대사): 빨간색 (Red) + 읽기 순서 번호
    - `text_free` (말풍선 밖 텍스트): 노란색 (Yellow)
    """
    debug_img = image_bgr.copy()
    img_h, img_w = debug_img.shape[:2]

    thickness = max(2, int(round(min(img_h, img_w) / 500)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, min(img_h, img_w) / 1200.0)
    font_thickness = max(2, thickness)

    blue = (255, 100, 0)     # BGR 파란색: bubble
    red = (0, 0, 255)        # BGR 빨간색: text_bubble
    yellow = (0, 215, 255)   # BGR 노란색: text_free
    white = (255, 255, 255)
    black = (20, 20, 20)

    # 1) bubble 외곽선 (파란색)
    if bubbles:
        for bx1, by1, bx2, by2 in bubbles:
            cv2.rectangle(debug_img, (int(bx1), int(by1)), (int(bx2), int(by2)), blue, thickness)

    # 2) text_free (노란색)
    if text_frees:
        for fx1, fy1, fx2, fy2 in text_frees:
            cv2.rectangle(debug_img, (int(fx1), int(fy1)), (int(fx2), int(fy2)), yellow, thickness)

    # 3) 실제 OCR 대상 블록 (text_bubble=빨간색+번호, text_free=노란색+번호)
    for block in blocks:
        x1, y1, x2, y2 = block.bbox
        is_free = block.label == LABEL_TEXT_FREE
        box_color = yellow if is_free else red
        text_color = black if is_free else white

        cv2.rectangle(debug_img, (x1, y1), (x2, y2), box_color, thickness)

        label_str = str(block.id)
        (text_w, text_h), _ = cv2.getTextSize(label_str, font, font_scale, font_thickness)
        pad = 4

        badge_x1 = max(0, x1)
        badge_y1 = y1 - text_h - pad * 2
        if badge_y1 < 0:
            badge_y1 = y1
        badge_x2 = min(img_w - 1, badge_x1 + text_w + pad * 2)
        badge_y2 = min(img_h - 1, badge_y1 + text_h + pad * 2)

        cv2.rectangle(debug_img, (badge_x1, badge_y1), (badge_x2, badge_y2), box_color, thickness=-1)
        cv2.putText(
            debug_img,
            label_str,
            (badge_x1 + pad, badge_y2 - pad),
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return debug_img


# ==============================================================================
# 통합 1단계 파이프라인: RT-DETR-v2 탐지 + 매칭 + 정렬 + manga-ocr
# ==============================================================================
class MangaOCRPipeline:
    """
    `ogkalu/comic-text-and-bubble-detector` (RT-DETR-v2)와 `manga-ocr`를 통합한 1단계 파이프라인.
    """

    def __init__(
        self,
        model_id: str = RTDETR_MODEL_ID,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        mask_dilation_kernel: int = 7,
        force_cpu: bool = False,
    ) -> None:
        self.device = get_best_device(force_cpu=force_cpu)
        self.mask_dilation_kernel = mask_dilation_kernel
        print(f"[MangaOCRPipeline] 실행 디바이스: {self.device.upper()}")
        if self.device == "cuda":
            print(f"[MangaOCRPipeline] 인식된 GPU: {torch.cuda.get_device_name(0)}")

        self.detector = ComicTextDetector(
            model_id=model_id,
            models_dir=models_dir,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=self.device,
        )

        print(
            "[MangaOCRPipeline] manga-ocr 모델을 로드하는 중... "
            "(최초 실행 시 모델 자동 다운로드로 1~2분 소요될 수 있습니다)",
            flush=True,
        )
        try:
            self.ocr = MangaOcr(force_cpu=(self.device == "cpu"))
        except Exception as exc:
            if self.device != "cpu":
                print(
                    f"[MangaOCRPipeline] manga-ocr CUDA 로드 실패({exc}) → CPU 모드로 자동 전환합니다.",
                    flush=True,
                )
                self.device = "cpu"
                self.ocr = MangaOcr(force_cpu=True)
            else:
                raise
        print("[MangaOCRPipeline] 모든 모델 로드 완료!", flush=True)

    def process_image(
        self,
        image_path: str | Path,
        output_dir: str | Path = DEFAULT_OUTPUTS_DIR,
        save_outputs: bool = True,
        crop_padding: int = 4,
        y_tolerance: Optional[int] = None,
        include_text_free: bool = False,
        text_free_mode: Optional[str] = None,
        skip_sfx: bool = True,
        min_height_ratio: float = 0.012,
        skip_punct_only: bool = False,
    ) -> OCRPipelineResult:
        """
        단일 만화 이미지에 대해 RT-DETR-v2 탐지 → 말풍선 매칭 → 읽기 순서 정렬 → OCR을 수행합니다.
        """
        image_path = Path(image_path)
        image_bgr = _imread_unicode(image_path)
        img_h, img_w = image_bgr.shape[:2]

        resolved_tf_mode = _normalize_text_free_mode(text_free_mode, include_text_free)
        should_ocr_text_free = resolved_tf_mode in (TEXT_FREE_MODE_SMART, TEXT_FREE_MODE_ALL)

        # Step A: RT-DETR-v2로 bubble / text_bubble / text_free 탐지
        detected = self.detector.detect(image_bgr)
        bubbles = detected[LABEL_BUBBLE]
        text_bubbles = detected[LABEL_TEXT_BUBBLE]
        text_frees = detected[LABEL_TEXT_FREE]

        # Step B: bubble ↔ text_bubble 매칭 및 식자용 안전 영역(typeset_box) 계산
        matched_items = compute_typeset_boxes(
            bubbles=bubbles,
            text_bubbles=text_bubbles,
            text_frees=text_frees,
            img_w=img_w,
            img_h=img_h,
            include_text_free=should_ocr_text_free,
        )

        # Step C: 일본 만화 읽기 순서(오른쪽 위 → 왼쪽 아래) 정렬
        sorted_items = sort_manga_reading_order(
            matched_items,
            img_height=img_h,
            y_tolerance=y_tolerance,
        )

        # Step D: 각 박스를 크롭해 manga-ocr 실행 및 극소형/빈 박스/text_free 스마트 필터링
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        blocks: List[TextBlock] = []
        next_id = 1

        for item in sorted_items:
            bbox = item["bbox"]            # type: ignore[assignment]
            ts_box = item["typeset_box"]   # type: ignore[assignment]
            conf = float(item["confidence"])  # type: ignore[arg-type]
            label = str(item["label"])

            x1, y1, x2, y2 = bbox
            cx1 = max(0, x1 - crop_padding)
            cy1 = max(0, y1 - crop_padding)
            cx2 = min(img_w, x2 + crop_padding)
            cy2 = min(img_h, y2 + crop_padding)

            crop_rgb = image_rgb[cy1:cy2, cx1:cx2]
            if crop_rgb.size == 0:
                extracted_text = ""
            else:
                extracted_text = self.ocr(Image.fromarray(crop_rgb)).strip()

            if _should_filter_block(
                bbox=bbox,
                text=extracted_text,
                img_h=img_h,
                skip_small=skip_sfx,
                min_height_ratio=min_height_ratio,
                skip_punct_only=skip_punct_only,
            ):
                continue

            m_type = classify_margin_type(bbox, img_w, img_h, label=label)

            # 스마트 모드: text_free는 한자 포함, 순수 6글자 이상, 또는 외곽 여백 문구만 포함
            if label == LABEL_TEXT_FREE and resolved_tf_mode == TEXT_FREE_MODE_SMART:
                if not is_monologue_or_narration(extracted_text) and m_type is None:
                    print(f"[OCR Smart text_free] 효과음 제외: '{extracted_text}'")
                    continue
                tag = f"여백:{m_type}" if m_type else "독백/나레이션"
                print(f"[OCR Smart text_free] {tag} 포함: '{extracted_text}'")

            blocks.append(
                TextBlock(
                    id=next_id,
                    bbox=list(bbox),
                    typeset_box=list(ts_box),
                    label=label,
                    margin_type=m_type,
                    text=extracted_text,
                    confidence=conf,
                )
            )
            next_id += 1

        # Step E: 인페인팅용 글씨 픽셀 마스크 생성
        text_mask = build_inpainting_text_mask(
            image_bgr=image_bgr,
            blocks=blocks,
            dilation_kernel=self.mask_dilation_kernel,
        )

        bubble_boxes = [b[0] for b in bubbles]
        free_boxes = [f[0] for f in text_frees]

        result = OCRPipelineResult(
            image_path=str(image_path),
            image_width=img_w,
            image_height=img_h,
            blocks=blocks,
            text_mask=text_mask,
            bubbles=bubble_boxes,
            text_frees=free_boxes,
        )

        # Step F: 결과 파일 저장 (ocr_result.json, debug_boxes.png, text_mask.png)
        if save_outputs:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            json_path = out_dir / "ocr_result.json"
            debug_path = out_dir / "debug_boxes.png"
            mask_path = out_dir / "text_mask.png"

            result.json_path = str(json_path)
            result.debug_image_path = str(debug_path)
            result.mask_image_path = str(mask_path)

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result.to_json_dict(), f, ensure_ascii=False, indent=2)

            debug_img = draw_debug_boxes(
                image_bgr=image_bgr,
                blocks=blocks,
                bubbles=bubble_boxes,
                text_frees=free_boxes,
            )
            _imwrite_unicode(debug_path, debug_img)
            _imwrite_unicode(mask_path, text_mask)

        return result


# ==============================================================================
# 간편 호출 함수 및 CLI
# ==============================================================================
def run_ocr_pipeline(
    image_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    include_text_free: bool = False,
    force_cpu: bool = False,
) -> OCRPipelineResult:
    pipeline = MangaOCRPipeline(force_cpu=force_cpu)
    return pipeline.process_image(
        image_path=image_path,
        output_dir=output_dir,
        include_text_free=include_text_free,
    )


def _find_default_sample_image() -> Path:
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
        description="1단계: RT-DETR-v2 만화 말풍선/텍스트 탐지 및 일본어 OCR 테스트"
    )
    parser.add_argument("--image", type=str, default=None, help="입력 만화 이미지 경로")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUTS_DIR), help="결과 저장 폴더")
    parser.add_argument("--conf", type=float, default=0.35, help="탐지 신뢰도 임계값 (기본값: 0.35)")
    parser.add_argument("--include-text-free", action="store_true", help="말풍선 밖 텍스트(text_free) 포함")
    parser.add_argument("--cpu", action="store_true", help="CPU 강제 실행")
    args = parser.parse_args()

    image_path = Path(args.image) if args.image else _find_default_sample_image()
    if not image_path.exists():
        print(f"[오류] 테스트 이미지가 없습니다: {image_path}")
        sys.exit(1)

    pipeline = MangaOCRPipeline(conf_threshold=args.conf, force_cpu=args.cpu)
    result = pipeline.process_image(
        image_path=image_path,
        output_dir=args.output,
        include_text_free=args.include_text_free,
    )

    print("\n================ [RT-DETR-v2 + OCR 결과] ================")
    print(f"탐지된 bubble={len(result.bubbles)}개 | text_free={len(result.text_frees)}개 | OCR 완료={len(result.blocks)}개")
    for blk in result.blocks:
        print(
            f"  [{blk.id:02d}] ({blk.label}) bbox={blk.bbox} | "
            f"typeset_box={blk.typeset_box} | conf={blk.confidence:.2f} -> {blk.text}"
        )
    print(f"  - 디버그 이미지: {result.debug_image_path}")


if __name__ == "__main__":
    main()
