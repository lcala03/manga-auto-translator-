"""
일본어 만화 자동 역식(번역 + 식자) 웹 앱 - 다중 사용자 지원 Gradio 스튜디오
(단일 이미지 정밀 편집 + 여러 장 일괄 역식 & ZIP 다운로드)

[다중 사용자 설계 포인트]
1. 세션별 작업 폴더 격리 (`outputs/sessions/<session_id>/`):
   여러 사용자가 동시에 접속해 역식을 실행해도 이미지·JSON·ZIP 파일이 서로 덮어쓰이지 않습니다.
2. 사용자별 API 키(BYOK) 지원:
   각 사용자가 본인의 Gemini API 키를 브라우저에 직접 입력해 사용하며, 입력된 키는
   서버 디스크나 다른 세션에 절대 저장·공유되지 않습니다.
3. GPU 메모리 보호 큐 (`demo.queue` + 모델 로드 Lock):
   동시 요청이 몰려도 순차적으로 안전하게 처리해 GPU VRAM 초과를 방지합니다.

[실행 방법]
  python app.py                      # 로컬 실행 (http://127.0.0.1:7860)
  python app.py --host 0.0.0.0       # 같은 네트워크(LAN) 다른 기기에서 접속 허용
  python app.py --share              # Gradio 임시 공개 URL 생성 (외부 공유용)
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import torch

from modules.inpaint_module import MangaInpainter
from modules.ocr_module import (
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SAMPLES_DIR,
    MangaOCRPipeline,
    _imread_unicode,
    draw_debug_boxes,
)
from modules.translate_module import (
    DEFAULT_ENGINE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MangaTranslator,
)
from modules.typeset_module import (
    MangaTypesetter,
    list_available_korean_fonts,
)


# ==============================================================================
# 스레드 안전한 모델 싱글톤 캐시 (최초 요청 시 1회만 GPU/메모리에 로드)
# ==============================================================================
_MODEL_LOCK = threading.Lock()
_OCR_PIPELINE: Optional[MangaOCRPipeline] = None
_INPAINTER: Optional[MangaInpainter] = None

SESSIONS_ROOT = DEFAULT_OUTPUTS_DIR / "sessions"


def _get_ocr_pipeline(conf_threshold: float) -> MangaOCRPipeline:
    global _OCR_PIPELINE
    with _MODEL_LOCK:
        if _OCR_PIPELINE is None:
            _OCR_PIPELINE = MangaOCRPipeline(conf_threshold=conf_threshold)
        else:
            _OCR_PIPELINE.detector.conf_threshold = conf_threshold
    return _OCR_PIPELINE


def _get_inpainter(force_lama: bool) -> MangaInpainter:
    global _INPAINTER
    with _MODEL_LOCK:
        if _INPAINTER is None:
            _INPAINTER = MangaInpainter(force_lama=force_lama)
        else:
            _INPAINTER.force_lama = force_lama
    return _INPAINTER


def _ensure_session_dir(session_id: Optional[str]) -> Tuple[str, Path]:
    """사용자 브라우저 세션별 고유 디렉터리를 반환합니다."""
    sid = session_id if session_id else uuid.uuid4().hex[:12]
    session_dir = SESSIONS_ROOT / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    return sid, session_dir


def _get_gpu_status_markdown() -> str:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"**실행 환경**: `CUDA GPU 가속 활성` ({gpu_name})"
    return "**실행 환경**: `CPU 모드` (CUDA GPU가 감지되지 않았습니다)"


def _bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _normalize_table_rows(table_data: Any) -> List[List[Any]]:
    """Gradio Dataframe 입력(list 또는 pandas DataFrame)을 2차원 리스트로 정규화합니다."""
    if table_data is None:
        return []
    if hasattr(table_data, "values"):
        return table_data.values.tolist()
    if isinstance(table_data, list):
        return table_data
    return []


# ==============================================================================
# 공통 단일 페이지 처리 코어 (단일 모드 & 일괄 배치 모드 공용)
# ==============================================================================
def _process_single_page_core(
    image_path: str | Path,
    out_dir: Path,
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    font_path: Optional[str],
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
    final_filename: str = "final_translated.png",
) -> dict:
    """단일 이미지에 대해 1~3단계 전체 파이프라인을 수행하고 결과 딕셔너리를 반환합니다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = out_dir / "cleaned.png"
    translated_json_path = out_dir / "translated_result.json"
    final_path = out_dir / final_filename

    # 1) 1단계: 텍스트 영역 탐지 + 읽기 순서 정렬 + 일본어 OCR
    ocr_pipeline = _get_ocr_pipeline(conf_threshold=float(conf_threshold))
    ocr_result = ocr_pipeline.process_image(image_path=image_path, output_dir=out_dir, save_outputs=True)

    orig_bgr = _imread_unicode(image_path)
    debug_rgb = _bgr_to_rgb(draw_debug_boxes(orig_bgr, ocr_result.blocks))

    # 2) 2단계-1: 하이브리드 글씨 지우기 (단색 고속 채우기 + LaMa 인페인팅)
    inpainter = _get_inpainter(force_lama=bool(force_lama))
    inpaint_result = inpainter.inpaint_from_ocr_result(
        ocr_result=ocr_result,
        output_path=cleaned_path,
        save_output=True,
    )
    cleaned_rgb = _bgr_to_rgb(inpaint_result.cleaned_image_bgr)

    # 3) 2단계-2: 문맥 기반 한국어 번역 (Gemini / Ollama / 수동 모드)
    blocks_for_typeset: List[dict] = []
    translate_note = ""

    if engine == "skip":
        blocks_for_typeset = [
            {
                "id": blk.id,
                "original": blk.text,
                "translated": blk.text,
                "bbox": blk.bbox,
                "confidence": round(float(blk.confidence), 4),
            }
            for blk in ocr_result.blocks
        ]
        translate_note = "번역 건너뜀(수동 모드)"
        json_payload = {
            "engine": "skip",
            "model": "manual",
            "image_path": str(image_path),
            "num_blocks": len(blocks_for_typeset),
            "translations": blocks_for_typeset,
        }
        with open(translated_json_path, "w", encoding="utf-8") as f:
            json.dump(json_payload, f, ensure_ascii=False, indent=2)
    else:
        try:
            api_key_clean = gemini_api_key.strip() if gemini_api_key else None
            translator = MangaTranslator(
                engine=engine,  # type: ignore[arg-type]
                gemini_model=(gemini_model.strip() or DEFAULT_GEMINI_MODEL),
                gemini_api_key=api_key_clean,
                ollama_model=(ollama_model.strip() or DEFAULT_OLLAMA_MODEL),
                ollama_url=(ollama_url.strip() or DEFAULT_OLLAMA_URL),
                timeout_seconds=40,
            )
            trans_result = translator.translate_from_ocr_result(
                ocr_result=ocr_result,
                output_path=translated_json_path,
                save_output=True,
            )
            blocks_for_typeset = [b.to_dict() for b in trans_result.blocks]
            json_payload = trans_result.to_json_dict()
            translate_note = f"번역 완료 ({trans_result.engine} / `{trans_result.model}`)"
        except Exception as exc:
            blocks_for_typeset = [
                {
                    "id": blk.id,
                    "original": blk.text,
                    "translated": blk.text,
                    "bbox": blk.bbox,
                    "confidence": round(float(blk.confidence), 4),
                }
                for blk in ocr_result.blocks
            ]
            json_payload = {
                "engine": engine,
                "error": str(exc),
                "translations": blocks_for_typeset,
            }
            translate_note = f"번역 오류 → 원문 임시 표시 (`{exc}`)"

    # 4) 3단계: 한국어 식자 렌더링
    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
    )
    typeset_result = typesetter.render(
        cleaned_image_path=cleaned_path,
        blocks=blocks_for_typeset,
        output_path=final_path,
        save_output=True,
    )
    final_rgb = _bgr_to_rgb(typeset_result.final_image_bgr)

    return {
        "final_rgb": final_rgb,
        "cleaned_rgb": cleaned_rgb,
        "debug_rgb": debug_rgb,
        "text_mask": ocr_result.text_mask,
        "blocks": blocks_for_typeset,
        "json_payload": json_payload,
        "cleaned_path": str(cleaned_path),
        "final_path": str(final_path),
        "solid_count": len(inpaint_result.solid_filled_ids),
        "lama_count": len(inpaint_result.lama_inpainted_ids),
        "translate_note": translate_note,
    }


# ==============================================================================
# 1) 단일 이미지 파이프라인 핸들러 (세션별 격리 저장)
# ==============================================================================
def run_full_pipeline(
    image_path: Optional[str],
    session_id: Optional[str],
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    font_path: Optional[str],
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    List[List[Any]],
    str,
    Optional[str],
    str,
    str,
    Optional[str],
    List[dict],
]:
    sid, session_dir = _ensure_session_dir(session_id)
    if not image_path:
        return (
            None, None, None, None, [], "{}", None,
            "먼저 일본어 만화 이미지를 업로드하거나 아래 테스트 샘플을 클릭해 주세요.",
            sid, None, [],
        )

    single_dir = session_dir / "single"
    res = _process_single_page_core(
        image_path=image_path,
        out_dir=single_dir,
        engine=engine,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        font_path=font_path,
        stroke_width=stroke_width,
        max_font_size=max_font_size,
        conf_threshold=conf_threshold,
        force_lama=force_lama,
    )

    blocks = res["blocks"]
    table_rows = [
        [
            b["id"],
            b["original"],
            b["translated"],
            f"[{b['bbox'][0]}, {b['bbox'][1]}, {b['bbox'][2]}, {b['bbox'][3]}]",
        ]
        for b in blocks
    ]
    json_text = json.dumps(res["json_payload"], ensure_ascii=False, indent=2)
    status_msg = (
        f"**완료!** 말풍선 **{len(blocks)}개** 처리 "
        f"(단색 고속 {res['solid_count']}개 / LaMa {res['lama_count']}개) | {res['translate_note']}"
    )

    return (
        res["final_rgb"],
        res["cleaned_rgb"],
        res["debug_rgb"],
        res["text_mask"],
        table_rows,
        json_text,
        res["final_path"],
        status_msg,
        sid,
        res["cleaned_path"],
        blocks,
    )


# ==============================================================================
# 2) 여러 장 일괄 역식(Batch) 핸들러 + 멀티페이지 묶음 번역 + ZIP 다운로드
# ==============================================================================
def run_batch_pipeline(
    file_paths: Optional[List[str]],
    session_id: Optional[str],
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    font_path: Optional[str],
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
    progress=gr.Progress(),
) -> Tuple[List[Tuple[np.ndarray, str]], Optional[str], str, str]:
    sid, session_dir = _ensure_session_dir(session_id)
    if not file_paths:
        return [], None, "먼저 일괄 역식할 일본어 만화 이미지를 여러 장 선택해 주세요.", sid

    sorted_paths = sorted([Path(p) for p in file_paths], key=lambda p: p.name.lower())
    batch_root = session_dir / f"batch_{int(time.time())}"
    batch_root.mkdir(parents=True, exist_ok=True)
    zip_path = session_dir / "batch_translated.zip"

    ocr_pipeline = _get_ocr_pipeline(conf_threshold=float(conf_threshold))
    inpainter = _get_inpainter(force_lama=bool(force_lama))
    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
    )

    total = len(sorted_paths)
    page_records: List[dict] = []
    logs: List[str] = []

    # Phase A (0% ~ 55%): 모든 페이지 로컬 OCR + 하이브리드 인페인팅 일괄 수행
    for idx, img_path in enumerate(sorted_paths, start=1):
        progress(0.55 * (idx - 1) / total, desc=f"[1/3 OCR·지우기 {idx}/{total}] {img_path.name}")
        page_dir = batch_root / f"{idx:03d}_{img_path.stem}"
        page_dir.mkdir(parents=True, exist_ok=True)
        cleaned_path = page_dir / "cleaned.png"

        try:
            ocr_result = ocr_pipeline.process_image(
                image_path=img_path,
                output_dir=page_dir,
                save_outputs=True,
            )
            inpainter.inpaint_from_ocr_result(
                ocr_result=ocr_result,
                output_path=cleaned_path,
                save_output=True,
            )
            page_records.append(
                {
                    "idx": idx,
                    "img_path": img_path,
                    "page_dir": page_dir,
                    "cleaned_path": cleaned_path,
                    "final_name": f"{idx:03d}_{img_path.stem}_translated.png",
                    "blocks": [
                        {
                            "id": b.id,
                            "original": b.text,
                            "translated": b.text,
                            "bbox": b.bbox,
                            "confidence": round(float(b.confidence), 4),
                        }
                        for b in ocr_result.blocks
                    ],
                    "note": "",
                    "error": None,
                }
            )
        except Exception as exc:
            page_records.append(
                {
                    "idx": idx,
                    "img_path": img_path,
                    "page_dir": page_dir,
                    "cleaned_path": cleaned_path,
                    "final_name": f"{idx:03d}_{img_path.stem}_translated.png",
                    "blocks": [],
                    "note": "",
                    "error": str(exc),
                }
            )

    # Phase B (55% ~ 85%): 3장(최대 25대사)씩 묶어 초고속 일괄 번역 + 자동 재시도
    if engine != "skip":
        api_key_clean = gemini_api_key.strip() if gemini_api_key else None
        translator = MangaTranslator(
            engine=engine,  # type: ignore[arg-type]
            gemini_model=(gemini_model.strip() or DEFAULT_GEMINI_MODEL),
            gemini_api_key=api_key_clean,
            ollama_model=(ollama_model.strip() or DEFAULT_OLLAMA_MODEL),
            ollama_url=(ollama_url.strip() or DEFAULT_OLLAMA_URL),
            timeout_seconds=40,
        )

        chunks: List[List[dict]] = []
        current_chunk: List[dict] = []
        current_blk_count = 0
        for rec in page_records:
            if rec["error"] or not rec["blocks"]:
                continue
            if current_chunk and (len(current_chunk) >= 3 or current_blk_count + len(rec["blocks"]) > 25):
                chunks.append(current_chunk)
                current_chunk = []
                current_blk_count = 0
            current_chunk.append(rec)
            current_blk_count += len(rec["blocks"])
        if current_chunk:
            chunks.append(current_chunk)

        num_chunks = max(1, len(chunks))
        for c_idx, chunk in enumerate(chunks, start=1):
            p_start = chunk[0]["idx"]
            p_end = chunk[-1]["idx"]
            progress(
                0.55 + 0.30 * (c_idx - 1) / num_chunks,
                desc=f"[2/3 문맥 번역 {c_idx}/{num_chunks}] {p_start}~{p_end}페이지 묶음 번역 중...",
            )

            flat_blocks: List[dict] = []
            mapping: List[Tuple[dict, dict]] = []
            gid = 1
            for rec in chunk:
                for blk in rec["blocks"]:
                    flat_blocks.append({"id": gid, "text": blk["original"], "bbox": blk["bbox"]})
                    mapping.append((rec, blk))
                    gid += 1

            chunk_success = False
            last_err = ""
            for attempt in range(1, 4):
                try:
                    trans_res = translator.translate_blocks(
                        blocks=flat_blocks,
                        save_output=False,
                        raise_on_parse_error=True,
                    )
                    trans_by_gid = {tb.id: tb.translated for tb in trans_res.blocks}
                    for g_i, (rec, blk) in enumerate(mapping, start=1):
                        if g_i in trans_by_gid:
                            blk["translated"] = trans_by_gid[g_i]
                    for rec in chunk:
                        rec["note"] = f"번역 완료 ({trans_res.engine} / `{trans_res.model}`)"
                    chunk_success = True
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < 3:
                        wait_s = 3 * attempt
                        progress(
                            0.55 + 0.30 * (c_idx - 1) / num_chunks,
                            desc=f"[2/3 문맥 번역 {c_idx}/{num_chunks}] 일시 오류, {wait_s}초 후 재시도 ({attempt}/3)...",
                        )
                        time.sleep(wait_s)

            # 묶음 재시도 실패 시 1장씩 개별 재시도
            if not chunk_success:
                for rec in chunk:
                    try:
                        time.sleep(2)
                        single_blocks = [
                            {"id": b["id"], "text": b["original"], "bbox": b["bbox"]}
                            for b in rec["blocks"]
                        ]
                        single_res = translator.translate_blocks(blocks=single_blocks, save_output=False)
                        s_map = {tb.id: tb.translated for tb in single_res.blocks}
                        for blk in rec["blocks"]:
                            if blk["id"] in s_map:
                                blk["translated"] = s_map[blk["id"]]
                        rec["note"] = f"개별 재시도 번역 완료 ({single_res.engine} / `{single_res.model}`)"
                    except Exception as exc2:
                        rec["note"] = f"번역 오류 → 원문 유지 (`{exc2 or last_err}`)"

            if c_idx < num_chunks:
                time.sleep(1.5)
    else:
        for rec in page_records:
            rec["note"] = "번역 건너뜀(수동 모드)"

    # Phase C (85% ~ 100%): 모든 페이지 한국어 식자 + ZIP 생성
    gallery_items: List[Tuple[np.ndarray, str]] = []
    saved_final_files: List[Path] = []

    for rec in page_records:
        idx = rec["idx"]
        img_path = rec["img_path"]
        progress(0.85 + 0.13 * (idx - 1) / total, desc=f"[3/3 한국어 식자 {idx}/{total}] {img_path.name}")

        if rec["error"]:
            logs.append(f"- **[{idx}/{total}] `{img_path.name}`**: 오류 발생 (`{rec['error']}`)")
            continue

        try:
            trans_json_path = rec["page_dir"] / "translated_result.json"
            with open(trans_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "engine": engine,
                        "image_path": str(img_path),
                        "num_blocks": len(rec["blocks"]),
                        "translations": rec["blocks"],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            final_path = rec["page_dir"] / rec["final_name"]
            t_res = typesetter.render(
                cleaned_image_path=rec["cleaned_path"],
                blocks=rec["blocks"],
                output_path=final_path,
                save_output=True,
            )
            gallery_items.append((_bgr_to_rgb(t_res.final_image_bgr), f"[{idx}/{total}] {img_path.name}"))
            saved_final_files.append(final_path)
            logs.append(
                f"- **[{idx}/{total}] `{img_path.name}`**: 말풍선 {len(rec['blocks'])}개 완료 ({rec['note']})"
            )
        except Exception as exc:
            logs.append(f"- **[{idx}/{total}] `{img_path.name}`**: 식자 오류 (`{exc}`)")

    progress(0.99, desc="ZIP 파일 생성 중...")
    zip_result: Optional[str] = None
    if saved_final_files:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fpath in saved_final_files:
                if fpath.exists():
                    zf.write(fpath, arcname=fpath.name)
        zip_result = str(zip_path)

    summary_md = (
        f"### 일괄 역식 완료 ({len(saved_final_files)}/{total}장 성공)\n\n" + "\n".join(logs)
    )
    return gallery_items, zip_result, summary_md, sid


# ==============================================================================
# 3) 수동 대사 수정 후 즉시 재식자 (단일 모드 전용)
# ==============================================================================
def retypeset_from_table(
    table_data: Any,
    session_id: Optional[str],
    cleaned_path: Optional[str],
    blocks_meta: List[dict],
    font_path: Optional[str],
    stroke_width: int,
    max_font_size: int,
) -> Tuple[Optional[np.ndarray], str, Optional[str], str]:
    if not cleaned_path or not Path(cleaned_path).exists() or not blocks_meta:
        return None, "{}", None, "먼저 [전체 자동 역식 실행]을 한 번 실행한 뒤 대사를 수정해 주세요."

    _, session_dir = _ensure_session_dir(session_id)
    single_dir = session_dir / "single"
    single_dir.mkdir(parents=True, exist_ok=True)

    rows = _normalize_table_rows(table_data)
    edited_by_id = {}
    for row in rows:
        if len(row) >= 3:
            try:
                edited_by_id[int(row[0])] = str(row[2])
            except (ValueError, TypeError):
                continue

    updated_blocks: List[dict] = []
    for blk in blocks_meta:
        b_copy = dict(blk)
        bid = int(b_copy["id"])
        if bid in edited_by_id:
            b_copy["translated"] = edited_by_id[bid]
        updated_blocks.append(b_copy)

    final_path = single_dir / "final_translated.png"
    translated_json_path = single_dir / "translated_result.json"

    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
    )
    typeset_result = typesetter.render(
        cleaned_image_path=cleaned_path,
        blocks=updated_blocks,
        output_path=final_path,
        save_output=True,
    )

    json_payload = {
        "mode": "edited_retypeset",
        "num_blocks": len(updated_blocks),
        "translations": updated_blocks,
    }
    with open(translated_json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    return (
        _bgr_to_rgb(typeset_result.final_image_bgr),
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        str(final_path),
        f"**재식자 완료!** 수정된 대사 {len(updated_blocks)}개를 반영했습니다.",
    )


# ==============================================================================
# Gradio UI 레이아웃 구성 (다중 사용자 BYOK + 단일 탭 / 여러 장 일괄 탭)
# ==============================================================================
def build_ui() -> gr.Blocks:
    sample_file = DEFAULT_SAMPLES_DIR / "test.png"
    available_fonts = list_available_korean_fonts()
    default_font = available_fonts[0] if available_fonts else None
    has_env_gemini_key = bool(os.getenv("GEMINI_API_KEY"))

    with gr.Blocks(title="일본어 만화 자동 역식 웹 앱 (단일 + 다중 일괄)") as demo:
        # 브라우저 탭(사용자)마다 독립된 세션 ID와 작업 상태를 유지
        state_session_id = gr.State(value=None)
        state_cleaned_path = gr.State(value=None)
        state_blocks_meta = gr.State(value=[])

        key_badge = (
            "**서버 기본 Gemini 키**: `.env 설정됨` (아래 칸에 본인 키 입력 시 우선 적용)"
            if has_env_gemini_key
            else "**API 키 안내**: 아래 입력칸에 본인 Gemini API 키를 입력하거나 로컬 Ollama를 선택하세요"
        )
        gr.Markdown(
            "# 일본어 만화 자동 역식 웹 앱 (Manga Auto Translator)\n"
            f"{_get_gpu_status_markdown()} | {key_badge}\n\n"
            "일본어 만화 이미지를 올리면 **① 텍스트 탐지 & OCR → ② 하이브리드 LaMa 글씨 지우기 → ③ 문맥 기반 한국어 번역 → ④ 한국어 식자**까지 자동 처리합니다. "
            "(세션별 파일 격리 지원 — 입력하신 API 키는 서버에 저장되지 않습니다.)"
        )

        # ---------------- 상단 공통 설정 ----------------
        with gr.Accordion("공통 설정: 번역 엔진 (Gemini / Ollama) 및 인페인팅·식자 옵션", open=True):
            with gr.Row():
                engine_radio = gr.Radio(
                    choices=[
                        ("Gemini API (google-genai)", "gemini"),
                        ("로컬 Ollama", "ollama"),
                        ("번역 건너뛰기 (수동 편집 테스트)", "skip"),
                    ],
                    value=DEFAULT_ENGINE if DEFAULT_ENGINE in ("gemini", "ollama") else "gemini",
                    label="번역 엔진 선택",
                )
                gemini_key_box = gr.Textbox(
                    label="본인 Gemini API Key (Google AI Studio에서 발급 — 서버에 저장되지 않음)",
                    placeholder=(
                        "서버 .env 키가 설정되어 있습니다 (본인 키를 넣으면 우선 적용)"
                        if has_env_gemini_key
                        else "Google AI Studio API 키를 붙여넣으세요 (https://aistudio.google.com/apikey)"
                    ),
                    type="password",
                )
            with gr.Row():
                gemini_model_box = gr.Textbox(label="Gemini 모델명", value=DEFAULT_GEMINI_MODEL)
                ollama_model_box = gr.Textbox(label="Ollama 모델명", value=DEFAULT_OLLAMA_MODEL)
                ollama_url_box = gr.Textbox(label="Ollama API URL", value=DEFAULT_OLLAMA_URL)
            with gr.Row():
                font_dropdown = gr.Dropdown(
                    choices=available_fonts,
                    value=default_font,
                    label="한국어 폰트 선택 (fonts/ 폴더에 폰트 추가 가능)",
                )
                stroke_slider = gr.Slider(minimum=0, maximum=6, value=2, step=1, label="외곽선 두께 (px)")
                max_font_slider = gr.Slider(minimum=20, maximum=80, value=56, step=2, label="최대 폰트 크기 (px)")
                conf_slider = gr.Slider(minimum=0.1, maximum=0.9, value=0.4, step=0.05, label="텍스트 탐지 임계값")
            force_lama_chk = gr.Checkbox(
                value=False,
                label="모든 영역 LaMa 강제 실행 (체크 해제 시 단색 말풍선은 고속 채우기)",
            )

        # ---------------- 메인 기능 탭 ----------------
        with gr.Tabs():
            # ==================== 탭 A: 여러 장 일괄 역식 ====================
            with gr.Tab("여러 장 일괄 역식 (Batch)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_files = gr.File(
                            label="일본어 만화 이미지 여러 장 업로드 (Ctrl/Shift 다중 선택 또는 드래그)",
                            file_count="multiple",
                            file_types=["image"],
                            type="filepath",
                        )
                        batch_run_btn = gr.Button("선택한 이미지 전체 일괄 역식 실행", variant="primary", size="lg")
                        batch_zip_download = gr.File(label="일괄 역식 결과 ZIP 다운로드 (batch_translated.zip)")
                        batch_status_md = gr.Markdown("여러 장의 이미지를 올리고 일괄 역식 버튼을 눌러주세요.")

                    with gr.Column(scale=2):
                        batch_gallery = gr.Gallery(
                            label="일괄 역식 완료 미리보기 (클릭해서 크게 보기)",
                            columns=3,
                            height=640,
                            object_fit="contain",
                        )

            # ==================== 탭 B: 단일 이미지 정밀 편집 ====================
            with gr.Tab("단일 이미지 역식 & 대사 수정"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image = gr.Image(
                            label="일본어 만화 이미지 업로드",
                            type="filepath",
                            height=500,
                        )
                        run_btn = gr.Button("전체 자동 역식 실행 (1~3단계)", variant="primary", size="lg")
                        status_md = gr.Markdown("이미지를 올리고 **[전체 자동 역식 실행]** 버튼을 눌러주세요.")

                        if sample_file.exists():
                            gr.Examples(
                                examples=[[str(sample_file)]],
                                inputs=[input_image],
                                label="테스트 샘플 (클릭해서 바로 불러오기)",
                            )

                    with gr.Column(scale=1):
                        with gr.Tabs():
                            with gr.Tab("최종 역식본 (3단계)"):
                                final_output = gr.Image(label="한국어 식자 완료 이미지", height=540)
                            with gr.Tab("클린본 (2단계 인페인팅)"):
                                cleaned_output = gr.Image(label="원본 글씨 제거 이미지", height=540)
                            with gr.Tab("디버그 박스 (1단계 OCR)"):
                                debug_output = gr.Image(label="탐지 영역 & 읽기 순서 번호", height=540)
                            with gr.Tab("텍스트 마스크"):
                                mask_output = gr.Image(label="인페인팅용 이진 마스크", height=540)

                        download_file = gr.File(label="최종 역식본 다운로드 (final_translated.png)")

                gr.Markdown("### 대사 확인 및 수동 수정 (표의 '한국어 번역문' 셀을 더블클릭해 수정 후 재식자할 수 있습니다)")
                with gr.Row():
                    with gr.Column(scale=2):
                        dialogue_table = gr.Dataframe(
                            headers=["순서(ID)", "일본어 원문", "한국어 번역문 (편집 가능)", "좌표 [x1, y1, x2, y2]"],
                            datatype=["number", "str", "str", "str"],
                            interactive=True,
                            label="말풍선별 대사 목록",
                        )
                        retypeset_btn = gr.Button("수정된 대사로 다시 식자하기 (초고속 반영)", variant="secondary")
                    with gr.Column(scale=1):
                        json_output = gr.Code(label="translated_result.json 미리보기", language="json")

        # ---------------- 이벤트 바인딩 ----------------
        shared_settings = [
            engine_radio,
            gemini_key_box,
            gemini_model_box,
            ollama_model_box,
            ollama_url_box,
            font_dropdown,
            stroke_slider,
            max_font_slider,
            conf_slider,
            force_lama_chk,
        ]

        batch_run_btn.click(
            fn=run_batch_pipeline,
            inputs=[batch_files, state_session_id, *shared_settings],
            outputs=[batch_gallery, batch_zip_download, batch_status_md, state_session_id],
        )

        run_btn.click(
            fn=run_full_pipeline,
            inputs=[input_image, state_session_id, *shared_settings],
            outputs=[
                final_output,
                cleaned_output,
                debug_output,
                mask_output,
                dialogue_table,
                json_output,
                download_file,
                status_md,
                state_session_id,
                state_cleaned_path,
                state_blocks_meta,
            ],
        )

        retypeset_btn.click(
            fn=retypeset_from_table,
            inputs=[
                dialogue_table,
                state_session_id,
                state_cleaned_path,
                state_blocks_meta,
                font_dropdown,
                stroke_slider,
                max_font_slider,
            ],
            outputs=[
                final_output,
                json_output,
                download_file,
                status_md,
            ],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="일본어 만화 자동 역식 웹 앱 (Gradio)")
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        help="바인딩할 호스트 주소 (기본값: 127.0.0.1, 외부/LAN 접속 허용 시 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        help="웹 서버 포트 번호 (기본값: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=os.getenv("GRADIO_SHARE", "").lower() in ("1", "true", "yes"),
        help="Gradio 임시 공개 URL(*.gradio.live) 생성 여부",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="실행 시 브라우저 자동 열기 비활성화 (서버 배포 시 유용)",
    )
    args = parser.parse_args()

    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    demo = build_ui()
    # 동시 접속자가 몰려도 GPU VRAM이 터지지 않도록 동시 실행 수를 안전하게 제어
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=(not args.no_browser and args.host in ("127.0.0.1", "localhost")),
        allowed_paths=[str(DEFAULT_OUTPUTS_DIR), str(DEFAULT_SAMPLES_DIR)],
    )


if __name__ == "__main__":
    main()
