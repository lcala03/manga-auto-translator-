"""
제목·큰 효과음 전용 Gemini 이미지 편집 AI 교체 모듈 (하이브리드 리터칭)

[작동 순서]
1. 원본 이미지(지우기 전 원본)에서 대상 박스 주변 여백(상하좌우 28px)을 포함해 크롭합니다.
2. Gemini 이미지 편집 모델(기본: `gemini-nano-banana-2.1`, 설정에서 변경 가능)에
   크롭 이미지와 한국어 교체 프롬프트를 전송합니다.
3. 반환된 이미지를 크롭 크기에 정확히 맞춘 뒤, 가장자리 10px에 부드러운
   Gaussian Blur 알파 페더링 마스크를 적용해 클린본(`cleaned.png`) 위에 자연스럽게 합성합니다.
4. 언제든 원래대로 되돌릴 수 있도록 교체 직전의 클린본 크롭 영역을 백업 파일로 보관합니다.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_module import LABEL_TEXT_FREE, PROJECT_ROOT, _imread_unicode, _imwrite_unicode

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_IMAGE_EDIT_MODEL: str = os.getenv("GEMINI_IMAGE_EDIT_MODEL", "gemini-3.1-flash-lite-image")


def _extract_image_bytes_from_interaction(interaction: Any) -> Optional[bytes]:
    """`google-genai` Interactions 응답에서 생성/편집된 이미지 바이트를 추출합니다."""
    out_img = getattr(interaction, "output_image", None)
    if out_img is not None and getattr(out_img, "data", None):
        data = out_img.data
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)

    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                data = item.data
                return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    return None


def _build_feathered_alpha_mask(h: int, w: int, feather_px: int = 10) -> np.ndarray:
    """
    가장자리 `feather_px`(기본 10px)에 부드러운 Gaussian Blur 알파 페더링을 적용한
    `(h, w, 1)` float32 마스크(0.0 ~ 1.0)를 생성합니다.
    """
    f = max(2, min(int(feather_px), max(2, min(h, w) // 4)))
    mask = np.zeros((h, w), dtype=np.float32)
    mask[f : h - f, f : w - f] = 1.0
    ksize = f * 2 + 1
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=f * 0.6, sigmaY=f * 0.6)
    max_val = float(mask.max())
    if max_val > 1e-5:
        mask = np.clip(mask / max_val, 0.0, 1.0)
    return mask[:, :, np.newaxis]


def should_auto_ai_replace(block: Dict[str, Any], img_w: int, img_h: int) -> bool:
    """
    '큰 제목/효과음 자동 AI 교체' 옵션이 켜져 있을 때 자동 AI 교체를 태울 대상인지 판별합니다.
    - `text_free`이면서 `style`이 `title` 또는 `sfx_heavy`이고,
    - 면적이 페이지 전체의 1.2% 이상이거나 긴 변이 이미지의 14% 이상인 큰 박스만 선택합니다.
    """
    if str(block.get("label", "")) != LABEL_TEXT_FREE:
        return False
    style = str(block.get("style", "dialogue")).lower()
    if style not in ("title", "sfx_heavy"):
        return False
    bbox = block.get("bbox") or block.get("typeset_box")
    if not bbox or len(bbox) != 4:
        return False
    bw = max(1, int(bbox[2]) - int(bbox[0]))
    bh = max(1, int(bbox[3]) - int(bbox[1]))
    area_ratio = (bw * bh) / float(max(1, img_w * img_h))
    side_ratio = max(bw, bh) / float(max(1, max(img_w, img_h)))
    return area_ratio >= 0.012 or side_ratio >= 0.14


def replace_box_with_gemini_image(
    orig_image_path: str | Path,
    cleaned_image_path: str | Path,
    bbox: Sequence[int],
    translated_text: str,
    box_id: int,
    api_key: Optional[str] = None,
    model: str = DEFAULT_IMAGE_EDIT_MODEL,
    prompt_hint: str = "",
    margin_px: int = 28,
    feather_px: int = 10,
    timeout_seconds: int = 120,
) -> Dict[str, Any]:
    """
    원본 이미지에서 `bbox` 주변 `margin_px`(28px)를 크롭해 Gemini 이미지 편집 모델로
    일본어 텍스트만 한국어로 자연스럽게 교체한 뒤, 10px 알파 페더링으로 `cleaned_image_path`에 합성합니다.
    """
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY가 설정되어 있지 않습니다. 설정 패널 또는 `.env`에 Gemini API 키를 입력해 주세요."
        )

    orig_path = Path(orig_image_path)
    cleaned_path = Path(cleaned_image_path)
    if not orig_path.is_file():
        raise FileNotFoundError(f"원본 이미지를 찾을 수 없습니다: {orig_path}")
    if not cleaned_path.is_file():
        raise FileNotFoundError(f"클린본 이미지를 찾을 수 없습니다: {cleaned_path}")

    orig_bgr = _imread_unicode(orig_path)
    cleaned_bgr = _imread_unicode(cleaned_path)
    img_h, img_w = cleaned_bgr.shape[:2]
    if orig_bgr.shape[:2] != (img_h, img_w):
        orig_bgr = cv2.resize(orig_bgr, (img_w, img_h), interpolation=cv2.INTER_AREA)

    x1 = max(0, min(img_w - 1, int(bbox[0])))
    y1 = max(0, min(img_h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(img_w, int(bbox[2])))
    y2 = max(y1 + 1, min(img_h, int(bbox[3])))

    cx1 = max(0, x1 - int(margin_px))
    cy1 = max(0, y1 - int(margin_px))
    cx2 = min(img_w, x2 + int(margin_px))
    cy2 = min(img_h, y2 + int(margin_px))
    crop_w, crop_h = cx2 - cx1, cy2 - cy1

    # 복구용 백업 저장 (최초 교체 전 클린본 영역 보존)
    backup_path = cleaned_path.parent / f"ai_backup_box_{box_id}.png"
    if not backup_path.is_file():
        _imwrite_unicode(backup_path, cleaned_bgr[cy1:cy2, cx1:cx2])

    # 원본 크롭을 PNG base64로 인코딩
    orig_crop_rgb = cv2.cvtColor(orig_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(orig_crop_rgb).save(buf, format="PNG")
    crop_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Gemini 이미지 편집 프롬프트
    clean_text = (translated_text or "").strip()
    prompt = (
        f"원본 배경 그림, 붓글씨 질감, 색상, 기울기는 그대로 유지하고 "
        f"이미지 안의 일본어 텍스트만 한국어 '{clean_text}'으로 자연스럽게 교체해 줘. "
        "주변 그림과 구도, 해상도 비율은 절대 변형하지 마."
    )
    if prompt_hint and prompt_hint.strip():
        prompt += f"\n추가 요청: {prompt_hint.strip()}"

    try:
        from google import genai
    except ImportError as exc:
        raise ImportError("google-genai 패키지가 필요합니다: `pip install -U google-genai`") from exc

    active_model = (model or DEFAULT_IMAGE_EDIT_MODEL).strip() or DEFAULT_IMAGE_EDIT_MODEL
    print(f"[AI REPLACE] box_id={box_id}, model={active_model}, crop=({crop_w}x{crop_h}), text='{clean_text}'")

    client = genai.Client(
        api_key=key,
        http_options={"timeout": int(timeout_seconds * 1000)},
    )
    interaction = client.interactions.create(
        model=active_model,
        input=[
            {"type": "image", "mime_type": "image/png", "data": crop_b64},
            {"type": "text", "text": prompt},
        ],
        response_modalities=["image"],
        store=False,
    )

    edited_bytes = _extract_image_bytes_from_interaction(interaction)
    if not edited_bytes:
        raise RuntimeError(f"Gemini 모델({active_model})이 편집된 이미지를 반환하지 않았습니다.")

    edited_pil = Image.open(io.BytesIO(edited_bytes)).convert("RGB")
    edited_bgr = cv2.cvtColor(np.array(edited_pil), cv2.COLOR_RGB2BGR)
    if edited_bgr.shape[:2] != (crop_h, crop_w):
        edited_bgr = cv2.resize(edited_bgr, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4)

    # 가장자리 10px 부드러운 알파 페더링 블렌딩
    alpha = _build_feathered_alpha_mask(crop_h, crop_w, feather_px=feather_px)
    dst_roi = cleaned_bgr[cy1:cy2, cx1:cx2].astype(np.float32)
    blended = (edited_bgr.astype(np.float32) * alpha + dst_roi * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    cleaned_bgr[cy1:cy2, cx1:cx2] = blended
    _imwrite_unicode(cleaned_path, cleaned_bgr)

    print(f"[AI REPLACE] 합성 완료 -> {cleaned_path} (crop=[{cx1},{cy1},{cx2},{cy2}])")
    return {
        "ok": True,
        "model": active_model,
        "backup_path": str(backup_path),
        "crop_rect": [cx1, cy1, cx2, cy2],
    }


def restore_box_from_backup(
    cleaned_image_path: str | Path,
    backup_path: str | Path,
    crop_rect: Sequence[int],
) -> bool:
    """AI 교체 전 저장해 둔 클린본 백업 크롭을 복원합니다."""
    cleaned_path = Path(cleaned_image_path)
    b_path = Path(backup_path)
    if not cleaned_path.is_file() or not b_path.is_file() or len(crop_rect) != 4:
        return False

    cleaned_bgr = _imread_unicode(cleaned_path)
    backup_bgr = _imread_unicode(b_path)
    cx1, cy1, cx2, cy2 = [int(v) for v in crop_rect]
    ch, cw = cy2 - cy1, cx2 - cx1
    if backup_bgr.shape[:2] != (ch, cw):
        backup_bgr = cv2.resize(backup_bgr, (cw, ch), interpolation=cv2.INTER_AREA)

    cleaned_bgr[cy1:cy2, cx1:cx2] = backup_bgr
    _imwrite_unicode(cleaned_path, cleaned_bgr)
    print(f"[AI RESTORE] 원본 클린본 복구 완료 -> {cleaned_path} (crop=[{cx1},{cy1},{cx2},{cy2}])")
    return True
