"""
일본어 만화 자동 역식(번역 + 식자) 웹 앱 - 다중 사용자 지원 Gradio 스튜디오 (v2.2)
(RT-DETR-v2 말풍선 탐지 + 다중 페이지 일괄 처리 & 페이지별 1초 재식자 + 만화 전용 폰트 자동 설치 + 2-Pass 폰트 균일화)

[실행 방법]
  python app.py                      # 로컬 실행 (http://127.0.0.1:7860)
  python app.py --host 0.0.0.0       # 같은 네트워크(LAN) 다른 기기에서 접속 허용
  python app.py --share              # Gradio 임시 공개 URL 생성 (외부 공유용)
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from modules.ai_inpaint_module import (
    DEFAULT_IMAGE_EDIT_MODEL,
    replace_box_with_gemini_image,
    restore_box_from_backup,
    should_auto_ai_replace,
)
from modules.inpaint_module import MangaInpainter
from modules.ocr_module import (
    DATA_ROOT,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SAMPLES_DIR,
    PROJECT_ROOT,
    MangaOCRPipeline,
    _imread_unicode,
    _imwrite_unicode,
    draw_debug_boxes,
)
from modules.translate_module import (
    DEFAULT_ENGINE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MangaTranslator,
    load_glossary_file,
    save_glossary_file,
)
from modules.typeset_module import (
    DEFAULT_FONTS_DIR,
    MangaTypesetter,
    apply_margin_layout_and_padding,
    deduplicate_translated_blocks,
    ensure_default_manga_fonts,
    list_available_korean_fonts,
    resolve_style_fonts,
)

STATIC_DIR = PROJECT_ROOT / "static"
EDITOR_HTML_PATH = STATIC_DIR / "editor.html"


def _is_configured_gemini_key(raw: Optional[str]) -> bool:
    """`.env` 또는 입력칸의 Gemini API 키가 예시 플레이스홀더가 아닌 실제 키인지 판별합니다."""
    val = (raw or "").strip()
    if len(val) < 15:
        return False
    low = val.lower()
    placeholders = (
        "your_gemini_api_key",
        "your_api_key",
        "api_key_here",
        "placeholder",
        "example",
        "changeme",
        "여기에",
        "발급받은",
    )
    return not any(tok in low for tok in placeholders)


def ensure_first_run_files() -> None:
    """
    최초 실행 시 `.env`, `glossary.txt` 및 작업 폴더가 없으면 크래시 대신
    기본 빈 템플릿 파일을 안전하게 자동 생성합니다. (기존 파일이 있으면 절대 덮어쓰지 않음)
    """
    for d in (DEFAULT_OUTPUTS_DIR, DATA_ROOT / "models", DATA_ROOT / "fonts"):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    env_path = DATA_ROOT / ".env"
    env_example = PROJECT_ROOT / ".env.example"
    if not env_path.exists():
        try:
            if env_example.is_file():
                tpl = env_example.read_text(encoding="utf-8")
                tpl = tpl.replace("GEMINI_API_KEY=your_gemini_api_key_here", "GEMINI_API_KEY=")
                env_path.write_text(tpl, encoding="utf-8")
            else:
                env_path.write_text(
                    "TRANSLATE_ENGINE=gemini\nGEMINI_API_KEY=\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
                    encoding="utf-8",
                )
            print(f"[NAZUNA 초기화] 기본 설정 파일 생성 완료: {env_path}", flush=True)
        except Exception as exc:
            print(f"[NAZUNA 안내] .env 자동 생성 건너뜀: {exc}", flush=True)

    glossary_path = DATA_ROOT / "glossary.txt"
    if not glossary_path.exists():
        try:
            glossary_path.write_text("", encoding="utf-8")
            print(f"[NAZUNA 초기화] 빈 용어집 파일 생성 완료: {glossary_path}", flush=True)
        except Exception as exc:
            print(f"[NAZUNA 안내] glossary.txt 자동 생성 건너뜀: {exc}", flush=True)


ensure_first_run_files()

# 서버 측 세션 저장소: FastAPI POST /api/editor/save 와 Gradio UI 간 실시간 동기화용
_STORE_LOCK = threading.Lock()
_SESSION_STORE: Dict[str, Dict[str, Any]] = {}

# Gradio Svelte CSS 이후에 주입되는 최우선 흑백 만화책 테마 CSS
MANGA_THEME_CSS = """
/* ====== 순수 흑백 만화책(Monochrome Manga Panel & Ink) 테마 ====== */
:root, .dark, body, body.dark, .gradio-container, .gradio-container.dark {
  --font: 'Pretendard', -apple-system, BlinkMacSystemFont, 'Malgun Gothic', sans-serif !important;
  --font-mono: 'Pretendard', monospace !important;
  --body-background-fill: transparent !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f4f4f5 !important;
  --block-background-fill: rgba(255, 255, 255, 0.94) !important;
  --panel-background-fill: rgba(255, 255, 255, 0.94) !important;
  --input-background-fill: #ffffff !important;
  --body-text-color: #111111 !important;
  --body-text-color-subdued: #444444 !important;
  --block-label-text-color: #111111 !important;
  --block-title-text-color: #111111 !important;
  --color-accent: #111111 !important;
  --color-accent-soft: #efefef !important;
  --border-color-primary: #111111 !important;
  --border-color-accent: #111111 !important;
  --block-border-color: #111111 !important;
  --block-border-width: 2px !important;
  --block-radius: 4px !important;
  --container-radius: 4px !important;
  --button-large-radius: 4px !important;
  --button-small-radius: 4px !important;
  --checkbox-background-color: #ffffff !important;
  --checkbox-background-color-selected: #111111 !important;
  --checkbox-border-color: #111111 !important;
  --checkbox-border-color-selected: #111111 !important;
  --checkbox-label-text-color: #111111 !important;
  --checkbox-label-background-fill: #ffffff !important;
  --checkbox-label-background-fill-selected: #111111 !important;
  --checkbox-label-text-color-selected: #ffffff !important;
  --slider-color: #111111 !important;
  --button-primary-background-fill: #111111 !important;
  --button-primary-background-fill-hover: #ffffff !important;
  --button-primary-text-color: #ffffff !important;
  --button-primary-text-color-hover: #111111 !important;
  --button-primary-border-color: #111111 !important;
  --button-secondary-background-fill: #ffffff !important;
  --button-secondary-background-fill-hover: #111111 !important;
  --button-secondary-text-color: #111111 !important;
  --button-secondary-text-color-hover: #ffffff !important;
  --button-secondary-border-color: #111111 !important;
  --table-even-background-fill: #ffffff !important;
  --table-odd-background-fill: #f9f9fb !important;
  --table-row-focus: #ececec !important;
  --table-border-color: #111111 !important;
  --code-background-fill: #f0f0f0 !important;
  --input-border-color: #111111 !important;
  --shadow-drop: none !important;
}

/* 1) 파일 업로드/다운로드(gr.File) 테이블 영역 명시적 흰 배경 + 검정 글씨 + 1.5px 테두리 */
.gradio-container .file-preview,
.gradio-container table.file-preview,
.gradio-container .file-preview-holder,
.gradio-container .file-preview tbody,
.gradio-container .file-preview tr,
.gradio-container .file-preview td,
.gradio-container .file-preview th,
.gradio-container .file-preview .filename,
.gradio-container .file-preview a,
.gradio-container .file-preview td span {
  background: #ffffff !important;
  background-color: #ffffff !important;
  color: #111111 !important;
}
.gradio-container table.file-preview,
.gradio-container .file-preview {
  border: 1.5px solid #111111 !important;
  border-radius: 4px !important;
}
.gradio-container .file-preview tr:nth-child(even) td {
  background: #f9f9fb !important;
  background-color: #f9f9fb !important;
}
.gradio-container .file-preview td {
  border-color: #e4e4e7 !important;
}
.gradio-container .file-preview .download,
.gradio-container .file-preview .download a,
.gradio-container .file-preview .filesize,
.gradio-container .file-preview svg {
  color: #333333 !important;
  fill: #333333 !important;
  stroke: #333333 !important;
}

/* 2) 드롭다운 · 입력창 · 표 편집기(gr.Dataframe) · 마크다운 인라인 코드 통일 */
.gradio-container ul.options,
.gradio-container li.item,
.gradio-container .dropdown-menu,
.gradio-container .secondary-wrap,
.gradio-container .table-wrap,
.gradio-container .table-wrap table,
.gradio-container .table-wrap thead,
.gradio-container .table-wrap tbody,
.gradio-container .table-wrap th,
.gradio-container .table-wrap td,
.gradio-container .table-wrap td input,
.gradio-container .table-wrap .cell-wrap {
  background: #ffffff !important;
  background-color: #ffffff !important;
  color: #111111 !important;
}
.gradio-container .table-wrap th {
  background: #f4f4f5 !important;
  font-weight: 700 !important;
}
.gradio-container li.item:hover,
.gradio-container li.item.selected {
  background: #111111 !important;
  color: #ffffff !important;
}
.gradio-container .prose code,
.gradio-container .prose :not(pre) > code,
.gradio-container code,
.gradio-container pre {
  background: #f0f0f0 !important;
  background-color: #f0f0f0 !important;
  color: #111111 !important;
  border: 1px solid #cccccc !important;
  border-radius: 3px !important;
  padding: 1px 5px !important;
  font-weight: 600 !important;
}

html, body {
  margin: 0;
  padding: 0;
  min-height: 100vh;
  background-color: #ffffff !important;
  background-image:
    radial-gradient(rgba(17, 17, 17, 0.085) 1px, transparent 1px),
    linear-gradient(rgba(255, 255, 255, 0.72), rgba(255, 255, 255, 0.72)),
    url('/static/bg_nazuna.png') !important;
  background-size: 6px 6px, 100% 100%, 420px auto !important;
  background-repeat: repeat, no-repeat, repeat !important;
  background-attachment: fixed, fixed, fixed !important;
  color: #111111 !important;
  font-family: 'Pretendard', 'Malgun Gothic', sans-serif !important;
}

.gradio-container {
  background: transparent !important;
  max-width: 1420px !important;
  margin: 0 auto !important;
  padding: 16px 20px 32px !important;
  color: #111111 !important;
}

.manga-header-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(4px);
  border: 2.5px solid #111111;
  border-radius: 4px;
  box-shadow: 5px 5px 0px #111111;
  padding: 12px 18px;
  margin-bottom: 10px;
}
.manga-header-title {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
.manga-header-title h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 900;
  letter-spacing: -0.02em;
  color: #111111;
  line-height: 1.1;
}
.manga-header-sub {
  font-size: 12px;
  font-weight: 700;
  color: #555555;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.manga-header-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.manga-badge {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 700;
  border: 1.5px solid #111111;
  border-radius: 3px;
  background: #ffffff;
  color: #111111;
}
.manga-badge.dark {
  background: #111111;
  color: #ffffff;
}

.gradio-accordion,
.tabitem,
.gr-panel,
.block.padded:not(.batch-log-box) {
  background: rgba(255, 255, 255, 0.92) !important;
  backdrop-filter: blur(4px);
  border: 2px solid #111111 !important;
  border-radius: 4px !important;
  box-shadow: 4px 4px 0px #111111 !important;
}

.tab-nav {
  border-bottom: 2px solid #111111 !important;
  gap: 6px !important;
  margin-bottom: 8px !important;
  background: transparent !important;
}
.tab-nav button {
  background: rgba(255, 255, 255, 0.92) !important;
  color: #111111 !important;
  border: 2px solid #111111 !important;
  border-bottom: none !important;
  border-radius: 4px 4px 0 0 !important;
  font-weight: 700 !important;
  padding: 8px 16px !important;
  transition: all 0.12s ease !important;
}
.tab-nav button.selected {
  background: #111111 !important;
  color: #ffffff !important;
}

button.primary,
button.primary span {
  background: #111111 !important;
  color: #ffffff !important;
  border: 2px solid #111111 !important;
  border-radius: 4px !important;
  font-weight: 800 !important;
  box-shadow: 3px 3px 0px #111111 !important;
  transition: transform 0.1s ease, box-shadow 0.1s ease, background 0.12s ease, color 0.12s ease !important;
}
button.primary span { border: none !important; box-shadow: none !important; background: transparent !important; }
button.primary:hover,
button.primary:hover span {
  background: #ffffff !important;
  color: #111111 !important;
  transform: translate(2px, 2px) !important;
  box-shadow: 1px 1px 0px #111111 !important;
}
button.primary:hover span { transform: none !important; box-shadow: none !important; background: transparent !important; }

button.secondary,
.preset-bar button {
  background: #ffffff !important;
  color: #111111 !important;
  border: 1.5px solid #111111 !important;
  border-radius: 4px !important;
  font-weight: 700 !important;
  box-shadow: 2px 2px 0px #111111 !important;
  transition: transform 0.1s ease, background 0.12s ease, color 0.12s ease !important;
}
button.secondary:hover,
.preset-bar button:hover {
  background: #111111 !important;
  color: #ffffff !important;
  transform: translate(1px, 1px) !important;
}

input[type="checkbox"],
input[type="radio"],
input[type="range"] {
  accent-color: #111111 !important;
}
input[type="text"],
input[type="password"],
input[type="number"],
textarea,
select {
  background: #ffffff !important;
  color: #111111 !important;
  border: 1.5px solid #111111 !important;
  border-radius: 4px !important;
}

/* 일괄 역식 완료 로그 스크롤 박스 (단일 테두리 · 단일 스크롤바) */
.batch-log-box {
  max-height: 180px !important;
  overflow-y: auto !important;
  background: rgba(255, 255, 255, 0.96) !important;
  border: 2px solid #111111 !important;
  border-radius: 4px !important;
  padding: 10px 14px !important;
  box-shadow: 3px 3px 0px #111111 !important;
  font-size: 13px !important;
}
.batch-log-box .block,
.batch-log-box .padded,
.batch-log-box .prose,
.batch-log-box > div {
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
  max-height: none !important;
  overflow: visible !important;
  padding: 0 !important;
}

footer, .built-with, .show-api {
  display: none !important;
}
"""

# Pretendard 폰트 + 다크모드 차단 + iframe 저장 브리지
PARENT_BRIDGE_HEAD = """
<link rel="stylesheet" as="style" crossorigin href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css" />
<script>
(function forceLightMonochrome() {
  const stripDark = () => {
    document.documentElement.classList.remove("dark");
    if (document.body) document.body.classList.remove("dark");
  };
  stripDark();
  document.addEventListener("DOMContentLoaded", () => {
    stripDark();
    if (document.body) {
      new MutationObserver(stripDark).observe(document.body, { attributes: true, attributeFilter: ["class"] });
    }
  });
  new MutationObserver(stripDark).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
})();
window.addEventListener("message", function (event) {
  const msg = event.data;
  if (!msg || msg.type !== "MANGA_EDITOR_SAVED") return;
  const selector = msg.mode === "batch" ? "#btn_refresh_batch_editor" : "#btn_refresh_single_editor";
  const wrap = document.querySelector(selector);
  if (!wrap) return;
  const btn = wrap.tagName === "BUTTON" ? wrap : wrap.querySelector("button");
  if (btn) setTimeout(() => btn.click(), 50);
});
</script>
<link rel="icon" type="image/png" href="/static/nazuna_icon.png" />
"""


class EditorSaveRequest(BaseModel):
    session_id: str
    mode: str = "batch"       # "batch" 또는 "single"
    page_index: int = 0       # batch 모드에서 수정할 페이지 인덱스 (0-based)
    boxes: List[Dict[str, Any]]


class EditorAiReplaceRequest(BaseModel):
    session_id: str
    mode: str = "batch"
    page_index: int = 0
    box_id: int
    translated_text: Optional[str] = None
    prompt_hint: str = ""


class EditorAiRestoreRequest(BaseModel):
    session_id: str
    mode: str = "batch"
    page_index: int = 0
    box_id: int


class EditorInpaintPatchRequest(BaseModel):
    session_id: str
    mode: str = "batch"
    page_index: int = 0
    patch_mode: str = "solid"              # "solid" | "lama" | "restore_image"
    mask_data_uri: Optional[str] = None    # base64 PNG 마스크 (흰색=수정 영역)
    fill_color: str = "#FFFFFF"            # patch_mode=="solid" 채우기 Hex 색상
    image_data_uri: Optional[str] = None   # patch_mode=="restore_image" 복원용 클린본 URI


# ==============================================================================
# 스레드 안전한 모델 싱글톤 캐시 (최초 요청 시 1회만 GPU/메모리에 로드)
# ==============================================================================
_MODEL_LOCK = threading.Lock()
_OCR_PIPELINE: Optional[MangaOCRPipeline] = None
_INPAINTER: Optional[MangaInpainter] = None

SESSIONS_ROOT = DEFAULT_OUTPUTS_DIR / "sessions"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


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


def _load_rgb_image(path: str | Path) -> Optional[np.ndarray]:
    p = Path(path)
    if not p.is_file():
        return None
    return _bgr_to_rgb(_imread_unicode(p))


def _normalize_table_rows(table_data: Any) -> List[List[Any]]:
    """Gradio Dataframe 입력(list 또는 pandas DataFrame)을 2차원 리스트로 정규화합니다."""
    if table_data is None:
        return []
    if hasattr(table_data, "values"):
        return table_data.values.tolist()
    if isinstance(table_data, list):
        return table_data
    return []


def _expand_uploaded_images(file_paths: Sequence[str], extract_root: Path) -> List[Path]:
    """
    업로드된 파일 목록에서 일반 이미지와 `.zip` 내부 이미지를 모두 추출해
    파일명 순서대로 정렬된 이미지 경로 리스트를 반환합니다.
    """
    collected: List[Path] = []
    for raw_p in file_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        if p.suffix.lower() == ".zip":
            unzip_dir = extract_root / f"unzip_{p.stem}"
            unzip_dir.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    for member in sorted(zf.namelist()):
                        if member.endswith("/") or "__MACOSX" in member:
                            continue
                        ext = Path(member).suffix.lower()
                        if ext in IMAGE_EXTENSIONS:
                            safe_name = Path(member).name
                            out_file = unzip_dir / safe_name
                            out_file.write_bytes(zf.read(member))
                            collected.append(out_file)
            except Exception as exc:
                print(f"[경고] ZIP 압축 해제 실패 ({p.name}): {exc}")
        elif p.suffix.lower() in IMAGE_EXTENSIONS:
            collected.append(p)

    return sorted(collected, key=lambda x: x.name.lower())


def _build_batch_zip(pages: Sequence[dict], zip_path: Path) -> Optional[str]:
    """수정 반영된 모든 페이지 최종 이미지를 원본 순서대로 ZIP 파일로 묶습니다."""
    valid_files: List[Tuple[Path, str]] = []
    for page in pages:
        fp = Path(page.get("final_path", ""))
        if fp.is_file():
            valid_files.append((fp, page.get("final_name", fp.name)))
    if not valid_files:
        return None
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, arcname in valid_files:
            zf.write(fp, arcname=arcname)
    return str(zip_path)


def _blocks_to_editor_rows(blocks: Sequence[dict]) -> List[List[Any]]:
    """블록 리스트를 편집 표(Dataframe) 행 [ID, 원문, 번역문, 폰트크기]으로 변환합니다."""
    return [
        [
            int(b["id"]),
            str(b.get("original", "")),
            str(b.get("translated", "")),
            int(b.get("font_size") or 0),
        ]
        for b in blocks
    ]


def _build_gallery_from_pages(pages: Sequence[dict]) -> List[Tuple[str, str]]:
    """페이지 상태 목록에서 Gradio Gallery 표시용 (이미지 경로, 캡션) 리스트를 생성합니다."""
    total = len(pages)
    items: List[Tuple[str, str]] = []
    for p in pages:
        fp = p.get("final_path")
        if fp and Path(fp).is_file():
            items.append((str(fp), f"[{p['index']}/{total}] {p['filename']}"))
    return items


def _page_choice_label(page: dict, total: int) -> str:
    return f"{page['index']} / {total} — {page['filename']}"


def _build_editor_iframe_html(
    cleaned_path: Optional[str | Path],
    blocks: Sequence[dict],
    font_path: Optional[str],
    mode: str = "batch",
    session_id: str = "",
    page_index: int = 0,
) -> str:
    """
    독립된 `static/editor.html`에 클린본 이미지, 웹폰트(@font-face), 블록 JSON을 주입해
    Gradio `<script>` 차단 없이 100% 동작하는 `<iframe>` HTML을 생성합니다.
    """
    if not cleaned_path or not Path(cleaned_path).is_file():
        return (
            "<div style='padding:40px; text-align:center; color:#444444; background:rgba(255,255,255,0.94); "
            "border:2px dashed #111111; border-radius:4px; font-weight:700;'>"
            "먼저 역식을 실행하면 이곳에 마우스 인터랙티브 편집기가 표시됩니다."
            "</div>"
        )
    if not EDITOR_HTML_PATH.is_file():
        return "<div style='color:#ef4444; padding:20px;'>static/editor.html 파일을 찾을 수 없습니다.</div>"

    image_bgr = _imread_unicode(cleaned_path)
    img_h, img_w = image_bgr.shape[:2]

    # 배경 클린본을 경량 JPEG data URI로 인코딩 (CORS/공유 링크 환경에서도 100% 표시)
    pil_rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_rgb.save(buf, format="JPEG", quality=85)
    bg_data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    # fonts/ 폴더의 모든 폰트를 @font-face로 로드해 편집기에서도 스타일 폰트 그대로 표시
    all_fonts = list_available_korean_fonts(DEFAULT_FONTS_DIR, auto_download=False)
    style_fonts_map = resolve_style_fonts(
        DEFAULT_FONTS_DIR,
        overrides={"dialogue": font_path} if font_path else None,
    )
    font_face_rules: List[str] = []
    editor_fonts_meta: List[Dict[str, str]] = []
    seen_paths: set = set()
    for idx_f, fp_str in enumerate(all_fonts):
        fp_obj = Path(fp_str)
        if not fp_obj.is_file() or str(fp_obj) in seen_paths:
            continue
        seen_paths.add(str(fp_obj))
        fam = f"MangaFont_{idx_f}"
        enc = urllib.parse.quote(str(fp_obj.resolve()).replace("\\", "/"), safe="/:")
        font_face_rules.append(
            f"@font-face {{\n  font-family: '{fam}';\n  src: url('/gradio_api/file={enc}');\n  font-display: swap;\n}}"
        )
        editor_fonts_meta.append({"name": fp_obj.name, "path": str(fp_obj), "family": fam})

    if font_path and Path(font_path).is_file():
        encoded_font = urllib.parse.quote(str(Path(font_path).resolve()).replace("\\", "/"), safe="/:")
        font_face_rules.append(
            "@font-face {\n"
            "  font-family: 'MangaSelectedFont';\n"
            f"  src: url('/gradio_api/file={encoded_font}');\n"
            "  font-display: swap;\n"
            "}"
        )
    font_face_css = "\n".join(font_face_rules)

    # 각 블록의 배경 밝기(어두운 말풍선 여부) 계산
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    enriched_blocks: List[dict] = []
    for b in blocks:
        ts = b.get("typeset_box") or b.get("bbox")
        if not ts or len(ts) != 4:
            continue
        x1 = max(0, min(img_w - 1, int(ts[0])))
        y1 = max(0, min(img_h - 1, int(ts[1])))
        x2 = max(x1 + 1, min(img_w, int(ts[2])))
        y2 = max(y1 + 1, min(img_h, int(ts[3])))
        mean_luma = float(np.mean(gray[y1:y2, x1:x2]))
        st = str(b.get("style") or "dialogue")
        enriched_blocks.append(
            {
                "id": int(b.get("id", 0)),
                "original": str(b.get("original", "")),
                "translated": str(b.get("translated", "")),
                "bbox": b.get("bbox") or [x1, y1, x2, y2],
                "typeset_box": [x1, y1, x2, y2],
                "font_size": int(b.get("font_size") or b.get("rendered_font_size") or 24),
                "label": str(b.get("label", "text_bubble")),
                "style": st,
                "font_path": b.get("font_path") or style_fonts_map.get(st, font_path or ""),
                "angle": float(b.get("angle") or 0.0),
                "vertical": bool(b.get("vertical", False)),
                "ai_replaced": bool(b.get("ai_replaced", False)),
                "dark": mean_luma < 120.0,
                "text_color": str(b.get("text_color") or ("#FFFFFF" if mean_luma < 120.0 else "#000000")),
                "stroke_color": b.get("stroke_color"),
                "stroke_width": int(b.get("stroke_width") or 0),
            }
        )

    init_data = {
        "mode": mode,
        "session_id": session_id,
        "page_index": int(page_index),
        "img_w": img_w,
        "img_h": img_h,
        "bg_data_uri": bg_data_uri,
        "fonts": editor_fonts_meta,
        "style_fonts": style_fonts_map,
        "blocks": enriched_blocks,
    }
    init_json = json.dumps(init_data, ensure_ascii=False).replace("</", "<\\/")

    template = EDITOR_HTML_PATH.read_text(encoding="utf-8")
    css_p = STATIC_DIR / "editor.css"
    js_p = STATIC_DIR / "editor.js"
    asset_ver = str(
        int(max(
            css_p.stat().st_mtime if css_p.is_file() else 0,
            js_p.stat().st_mtime if js_p.is_file() else 0,
        ))
    )
    doc = (
        template.replace("__FONT_FACE_CSS__", font_face_css)
        .replace("__INIT_DATA_JSON__", init_json)
        .replace("__ASSET_VER__", asset_ver)
    )
    escaped_doc = html.escape(doc, quote=True)
    return (
        f'<iframe srcdoc="{escaped_doc}" '
        'style="width:100%; height:840px; border:2px solid #111111; border-radius:4px; background:#ffffff; box-shadow:4px 4px 0px #111111;" '
        'sandbox="allow-scripts allow-same-origin"></iframe>'
    )


# ==============================================================================
# 공통 단일 페이지 처리 코어
# ==============================================================================
def _process_single_page_core(
    image_path: str | Path,
    out_dir: Path,
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    glossary: str,
    use_vision: bool,
    text_free_mode: str,
    skip_sfx: bool,
    skip_punct_only: bool,
    min_box_height_pct: float,
    font_path: Optional[str],
    font_scale: float,
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
    preserve_original_color: bool = True,
    style_fonts: Optional[Dict[str, Optional[str]]] = None,
    auto_ai_replace: bool = False,
    image_edit_model: str = DEFAULT_IMAGE_EDIT_MODEL,
    separate_margins: bool = True,
    remove_margins: bool = False,
    side_margin_layout: str = "vertical",
    final_filename: str = "final_translated.png",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = out_dir / "cleaned.png"
    translated_json_path = out_dir / "translated_result.json"
    final_path = out_dir / final_filename

    # 1) 1단계: RT-DETR-v2 말풍선·텍스트 탐지 + 매칭 + 읽기 순서 정렬 + 일본어 OCR
    ocr_pipeline = _get_ocr_pipeline(conf_threshold=float(conf_threshold))
    ocr_result = ocr_pipeline.process_image(
        image_path=image_path,
        output_dir=out_dir,
        save_outputs=True,
        include_text_free=False,
        text_free_mode=str(text_free_mode or "smart"),
        skip_sfx=bool(skip_sfx),
        min_height_ratio=float(min_box_height_pct) / 100.0,
        skip_punct_only=bool(skip_punct_only),
    )

    orig_bgr = _imread_unicode(image_path)
    debug_rgb = _bgr_to_rgb(
        draw_debug_boxes(
            orig_bgr,
            ocr_result.blocks,
            bubbles=ocr_result.bubbles,
            text_frees=ocr_result.text_frees,
        )
    )

    # 2) 2단계-1: 하이브리드 글씨 지우기
    inpainter = _get_inpainter(force_lama=bool(force_lama))
    inpaint_result = inpainter.inpaint_from_ocr_result(
        ocr_result=ocr_result,
        output_path=cleaned_path,
        save_output=True,
    )
    cleaned_rgb = _bgr_to_rgb(inpaint_result.cleaned_image_bgr)

    # 3) 2단계-2: 문맥 기반 한국어 번역
    blocks_for_typeset: List[dict] = []
    translate_note = ""

    if engine == "skip":
        blocks_for_typeset = [
            {
                "id": blk.id,
                "original": blk.text,
                "translated": blk.text,
                "bbox": blk.bbox,
                "typeset_box": blk.typeset_box,
                "label": blk.label,
                "confidence": round(float(blk.confidence), 4),
                "font_size": 0,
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
                timeout_seconds=45,
                glossary=glossary,
                use_vision=bool(use_vision),
            )
            trans_result = translator.translate_from_ocr_result(
                ocr_result=ocr_result,
                output_path=translated_json_path,
                save_output=True,
            )
            blocks_for_typeset = [dict(b.to_dict(), font_size=0) for b in trans_result.blocks]
            json_payload = trans_result.to_json_dict()
            translate_note = f"번역 완료 ({trans_result.engine} / `{trans_result.model}`)"
        except Exception as exc:
            blocks_for_typeset = [
                {
                    "id": blk.id,
                    "original": blk.text,
                    "translated": blk.text,
                    "bbox": blk.bbox,
                    "typeset_box": blk.typeset_box,
                    "label": blk.label,
                    "confidence": round(float(blk.confidence), 4),
                    "font_size": 0,
                }
                for blk in ocr_result.blocks
            ]
            json_payload = {
                "engine": engine,
                "error": str(exc),
                "translations": blocks_for_typeset,
            }
            translate_note = f"번역 오류 → 원문 임시 표시 (`{exc}`)"

    # 3.4) 번역 직후 근접 동일/유사 대사 중복 블록 자동 삭제
    if blocks_for_typeset:
        blocks_for_typeset = deduplicate_translated_blocks(
            blocks_for_typeset,
            cleaned_image_path=cleaned_path,
        )

    # 3.5) 선택 옵션: 큰 제목/효과음 자동 AI 이미지 교체 (기본값 꺼짐)
    if auto_ai_replace and blocks_for_typeset:
        api_key_clean = (gemini_api_key or "").strip() or None
        orig_h, orig_w = orig_bgr.shape[:2]
        for blk in blocks_for_typeset:
            if should_auto_ai_replace(blk, orig_w, orig_h):
                try:
                    ai_res = replace_box_with_gemini_image(
                        orig_image_path=image_path,
                        cleaned_image_path=cleaned_path,
                        bbox=blk["bbox"],
                        translated_text=blk.get("translated", ""),
                        box_id=int(blk["id"]),
                        api_key=api_key_clean,
                        model=image_edit_model,
                    )
                    blk["ai_replaced"] = True
                    blk["ai_backup_path"] = ai_res["backup_path"]
                    blk["ai_crop_rect"] = ai_res["crop_rect"]
                except Exception as ai_exc:
                    print(f"[AI REPLACE] 자동 교체 건너뜀 (id={blk['id']}, Pillow 폴백): {ai_exc}")

    # 3.6) 4방향(상·하·좌·우) 외곽 여백 문구 분리 배치 / 단행본 모드 제외 / 안전 패딩 + 좌표 동기화
    effective_orig_path: str | Path = image_path
    margin_res = apply_margin_layout_and_padding(
        cleaned_image_path=cleaned_path,
        blocks=blocks_for_typeset,
        separate_margins=bool(separate_margins),
        remove_margins=bool(remove_margins),
        side_margin_layout=str(side_margin_layout or "vertical"),
    )
    if margin_res.get("padded"):
        tp, bp, lp, rp = margin_res["pads"]
        padded_orig = cv2.copyMakeBorder(
            orig_bgr, tp, bp, lp, rp, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        padded_orig_path = out_dir / "orig_padded.png"
        _imwrite_unicode(padded_orig_path, padded_orig)
        effective_orig_path = padded_orig_path
        cleaned_rgb = _bgr_to_rgb(_imread_unicode(cleaned_path))

    # 4) 3단계: 2-Pass 폰트 균일화 + 스타일 폰트 + 기울기 + 원본 글자 색상 자동 유지 한국어 식자 렌더링
    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        font_scale=float(font_scale),
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
        preserve_original_color=bool(preserve_original_color),
        style_fonts=style_fonts,
    )
    typeset_result = typesetter.render(
        cleaned_image_path=cleaned_path,
        blocks=blocks_for_typeset,
        output_path=final_path,
        save_output=True,
        original_image_path=effective_orig_path,
        preserve_original_color=bool(preserve_original_color),
    )
    final_rgb = _bgr_to_rgb(typeset_result.final_image_bgr)

    # 실제 렌더링된 폰트 크기와 추출된 글자/외곽선 색상을 각 블록에 기록
    for blk in blocks_for_typeset:
        bid = int(blk["id"])
        if typeset_result.block_font_sizes and bid in typeset_result.block_font_sizes:
            blk["rendered_font_size"] = typeset_result.block_font_sizes[bid]
        if typeset_result.block_styles and bid in typeset_result.block_styles:
            blk.update(typeset_result.block_styles[bid])
    if isinstance(json_payload, dict):
        json_payload["translations"] = blocks_for_typeset
        try:
            with open(translated_json_path, "w", encoding="utf-8") as f:
                json.dump(json_payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    return {
        "final_rgb": final_rgb,
        "cleaned_rgb": cleaned_rgb,
        "debug_rgb": debug_rgb,
        "text_mask": ocr_result.text_mask,
        "blocks": blocks_for_typeset,
        "json_payload": json_payload,
        "orig_image_path": str(effective_orig_path),
        "cleaned_path": str(cleaned_path),
        "final_path": str(final_path),
        "solid_count": len(inpaint_result.solid_filled_ids),
        "lama_count": len(inpaint_result.lama_inpainted_ids),
        "translate_note": translate_note,
    }


# ==============================================================================
# 1) 단일 이미지 파이프라인 핸들러
# ==============================================================================
def run_full_pipeline(
    image_path: Optional[str],
    session_id: Optional[str],
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    glossary: str,
    use_vision: bool,
    text_free_mode: str,
    skip_sfx: bool,
    skip_punct_only: bool,
    min_box_height_pct: float,
    font_path: Optional[str],
    font_scale: float,
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
    preserve_original_color: bool = True,
    font_shout: Optional[str] = None,
    font_sfx_heavy: Optional[str] = None,
    font_sfx_soft: Optional[str] = None,
    font_title: Optional[str] = None,
    auto_ai_replace: bool = False,
    image_edit_model: str = DEFAULT_IMAGE_EDIT_MODEL,
    separate_margins: bool = True,
    remove_margins: bool = False,
    side_margin_layout: str = "vertical",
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
            sid, None, [], _build_editor_iframe_html(None, [], font_path, mode="single"),
        )

    save_glossary_file(glossary)
    style_fonts_map = resolve_style_fonts(
        DEFAULT_FONTS_DIR,
        overrides={
            "dialogue": font_path,
            "shout": font_shout,
            "sfx_heavy": font_sfx_heavy,
            "sfx_soft": font_sfx_soft,
            "title": font_title,
        },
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
        glossary=glossary,
        use_vision=use_vision,
        text_free_mode=text_free_mode,
        skip_sfx=skip_sfx,
        skip_punct_only=skip_punct_only,
        min_box_height_pct=min_box_height_pct,
        font_path=font_path,
        font_scale=font_scale,
        stroke_width=stroke_width,
        max_font_size=max_font_size,
        conf_threshold=conf_threshold,
        force_lama=force_lama,
        preserve_original_color=preserve_original_color,
        style_fonts=style_fonts_map,
        auto_ai_replace=bool(auto_ai_replace),
        image_edit_model=(image_edit_model or DEFAULT_IMAGE_EDIT_MODEL).strip(),
        separate_margins=bool(separate_margins),
        remove_margins=bool(remove_margins),
        side_margin_layout=str(side_margin_layout or "vertical"),
    )

    blocks = res["blocks"]
    table_rows = _blocks_to_editor_rows(blocks)
    json_text = json.dumps(res["json_payload"], ensure_ascii=False, indent=2)
    status_msg = (
        f"**완료!** 말풍선 **{len(blocks)}개** 처리 "
        f"(단색 고속 {res['solid_count']}개 / LaMa {res['lama_count']}개) | {res['translate_note']}"
    )

    with _STORE_LOCK:
        _SESSION_STORE.setdefault(sid, {})["single"] = {
            "orig_image_path": res.get("orig_image_path") or str(image_path),
            "cleaned_path": res["cleaned_path"],
            "final_path": res["final_path"],
            "blocks": blocks,
            "font_path": font_path,
            "style_fonts": style_fonts_map,
            "font_scale": float(font_scale),
            "stroke_width": int(stroke_width),
            "max_font_size": int(max_font_size),
            "gemini_api_key": (gemini_api_key or "").strip() or None,
            "image_edit_model": (image_edit_model or DEFAULT_IMAGE_EDIT_MODEL).strip(),
        }

    editor_html = _build_editor_iframe_html(
        cleaned_path=res["cleaned_path"],
        blocks=blocks,
        font_path=font_path,
        mode="single",
        session_id=sid,
        page_index=0,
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
        editor_html,
    )


def retypeset_single_from_table(
    table_data: Any,
    session_id: Optional[str],
    cleaned_path: Optional[str],
    blocks_meta: List[dict],
    font_path: Optional[str],
    font_scale: float,
    stroke_width: int,
    max_font_size: int,
) -> Tuple[Optional[np.ndarray], str, Optional[str], str, List[dict]]:
    if not cleaned_path or not Path(cleaned_path).exists() or not blocks_meta:
        return None, "{}", None, "먼저 [전체 자동 역식 실행]을 한 번 실행한 뒤 대사를 수정해 주세요.", blocks_meta, _build_editor_iframe_html(None, [], font_path, "single")

    _, session_dir = _ensure_session_dir(session_id)
    single_dir = session_dir / "single"
    single_dir.mkdir(parents=True, exist_ok=True)

    rows = _normalize_table_rows(table_data)
    edited_map: dict[int, Tuple[str, int]] = {}
    for row in rows:
        if len(row) >= 3:
            try:
                bid = int(row[0])
                new_text = str(row[2]) if row[2] is not None else ""
                new_fs = int(row[3]) if (len(row) >= 4 and str(row[3]).strip() != "") else 0
                edited_map[bid] = (new_text, max(0, new_fs))
            except (ValueError, TypeError):
                continue

    updated_blocks: List[dict] = []
    for blk in blocks_meta:
        b_copy = dict(blk)
        bid = int(b_copy["id"])
        if bid in edited_map:
            b_copy["translated"], b_copy["font_size"] = edited_map[bid]
        updated_blocks.append(b_copy)

    final_path = single_dir / "final_translated.png"
    translated_json_path = single_dir / "translated_result.json"

    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        font_scale=float(font_scale),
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

    if typeset_result.block_font_sizes:
        for blk in updated_blocks:
            bid = int(blk["id"])
            if bid in typeset_result.block_font_sizes:
                blk["rendered_font_size"] = typeset_result.block_font_sizes[bid]

    with _STORE_LOCK:
        _SESSION_STORE.setdefault(session_id or "", {})["single"] = {
            "cleaned_path": cleaned_path,
            "final_path": str(final_path),
            "blocks": updated_blocks,
            "font_path": font_path,
            "font_scale": float(font_scale),
            "stroke_width": int(stroke_width),
            "max_font_size": int(max_font_size),
        }

    editor_html = _build_editor_iframe_html(
        cleaned_path=cleaned_path,
        blocks=updated_blocks,
        font_path=font_path,
        mode="single",
        session_id=session_id or "",
        page_index=0,
    )

    return (
        _bgr_to_rgb(typeset_result.final_image_bgr),
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        str(final_path),
        f"**재식자 완료!** 수정된 대사 {typeset_result.rendered_count}개를 반영했습니다.",
        updated_blocks,
        editor_html,
    )


def refresh_single_from_store(
    session_id: Optional[str],
    cleaned_path: Optional[str],
    blocks_meta: List[dict],
    font_path: Optional[str],
):
    """POST /api/editor/save 로 서버에 저장된 단일 페이지 최신 결과를 Gradio UI에 즉시 동기화합니다."""
    with _STORE_LOCK:
        entry = _SESSION_STORE.get(session_id or "", {}).get("single")
    if not entry:
        return None, _blocks_to_editor_rows(blocks_meta), "{}", None, "저장된 마우스 편집 내용이 없습니다.", blocks_meta, _build_editor_iframe_html(cleaned_path, blocks_meta, font_path, "single", session_id or "", 0)

    blocks = entry["blocks"]
    final_path = entry["final_path"]
    c_path = entry["cleaned_path"]
    f_path = entry.get("font_path") or font_path

    json_payload = {
        "mode": "interactive_canvas_saved",
        "num_blocks": len(blocks),
        "translations": blocks,
    }
    return (
        _load_rgb_image(final_path),
        _blocks_to_editor_rows(blocks),
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        str(final_path) if Path(final_path).is_file() else None,
        f"**마우스 편집 결과 반영 완료!** ({len(blocks)}개 말풍선 최신화)",
        blocks,
        _build_editor_iframe_html(c_path, blocks, f_path, mode="single", session_id=session_id or "", page_index=0),
    )


# ==============================================================================
# 2) 여러 장 일괄 역식(Batch) + 페이지별 상태 보관 + 1초 재식자 + ZIP 다운로드
# ==============================================================================
def run_batch_pipeline(
    file_paths: Optional[List[str]],
    session_id: Optional[str],
    engine: str,
    gemini_api_key: str,
    gemini_model: str,
    ollama_model: str,
    ollama_url: str,
    glossary: str,
    use_vision: bool,
    text_free_mode: str,
    skip_sfx: bool,
    skip_punct_only: bool,
    min_box_height_pct: float,
    font_path: Optional[str],
    font_scale: float,
    stroke_width: int,
    max_font_size: int,
    conf_threshold: float,
    force_lama: bool,
    preserve_original_color: bool = True,
    font_shout: Optional[str] = None,
    font_sfx_heavy: Optional[str] = None,
    font_sfx_soft: Optional[str] = None,
    font_title: Optional[str] = None,
    auto_ai_replace: bool = False,
    image_edit_model: str = DEFAULT_IMAGE_EDIT_MODEL,
    separate_margins: bool = True,
    remove_margins: bool = False,
    side_margin_layout: str = "vertical",
    progress=gr.Progress(),
):
    sid, session_dir = _ensure_session_dir(session_id)
    if not file_paths:
        return (
            [], None, "먼저 일괄 역식할 이미지 여러 장 또는 `.zip` 파일을 업로드해 주세요.",
            sid, [], 0, gr.update(choices=[], value=None), None, [],
            _build_editor_iframe_html(None, [], font_path, mode="batch"),
        )

    save_glossary_file(glossary)
    batch_root = session_dir / f"batch_{int(time.time())}"
    batch_root.mkdir(parents=True, exist_ok=True)
    zip_path = session_dir / "batch_translated.zip"

    sorted_paths = _expand_uploaded_images(file_paths, extract_root=batch_root)
    if not sorted_paths:
        return (
            [], None, "업로드된 파일(또는 ZIP) 안에서 지원되는 이미지 파일을 찾지 못했습니다.",
            sid, [], 0, gr.update(choices=[], value=None), None, [],
            _build_editor_iframe_html(None, [], font_path, mode="batch"),
        )

    ocr_pipeline = _get_ocr_pipeline(conf_threshold=float(conf_threshold))
    inpainter = _get_inpainter(force_lama=bool(force_lama))
    style_fonts_map = resolve_style_fonts(
        DEFAULT_FONTS_DIR,
        overrides={
            "dialogue": font_path,
            "shout": font_shout,
            "sfx_heavy": font_sfx_heavy,
            "sfx_soft": font_sfx_soft,
            "title": font_title,
        },
    )
    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        font_scale=float(font_scale),
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
        preserve_original_color=bool(preserve_original_color),
        style_fonts=style_fonts_map,
    )

    total = len(sorted_paths)
    page_records: List[dict] = []
    logs: List[str] = []

    # Phase A (0% ~ 55%): 전 페이지 로컬 OCR + 하이브리드 인페인팅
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
                include_text_free=False,
        text_free_mode=str(text_free_mode or "smart"),
                skip_sfx=bool(skip_sfx),
                min_height_ratio=float(min_box_height_pct) / 100.0,
                skip_punct_only=bool(skip_punct_only),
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
                            "typeset_box": b.typeset_box,
                            "label": b.label,
                            "confidence": round(float(b.confidence), 4),
                            "font_size": 0,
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

    # Phase B (55% ~ 85%): 3장(최대 25대사)씩 묶어 일괄 문맥 번역 + 자동 재시도
    if engine != "skip":
        api_key_clean = gemini_api_key.strip() if gemini_api_key else None
        translator = MangaTranslator(
            engine=engine,  # type: ignore[arg-type]
            gemini_model=(gemini_model.strip() or DEFAULT_GEMINI_MODEL),
            gemini_api_key=api_key_clean,
            ollama_model=(ollama_model.strip() or DEFAULT_OLLAMA_MODEL),
            ollama_url=(ollama_url.strip() or DEFAULT_OLLAMA_URL),
            timeout_seconds=45,
            glossary=glossary,
            use_vision=bool(use_vision),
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
        prev_page_context: List[str] = []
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

            chunk_vision_paths = [rec["img_path"] for rec in chunk] if use_vision else None
            chunk_success = False
            last_err = ""
            for attempt in range(1, 4):
                try:
                    trans_res = translator.translate_blocks(
                        blocks=flat_blocks,
                        save_output=False,
                        raise_on_parse_error=True,
                        vision_image_paths=chunk_vision_paths,
                        previous_context=prev_page_context if prev_page_context else None,
                    )
                    trans_by_gid = {tb.id: (tb.translated, tb.style) for tb in trans_res.blocks}
                    for g_i, (rec, blk) in enumerate(mapping, start=1):
                        if g_i in trans_by_gid:
                            blk["translated"], blk["style"] = trans_by_gid[g_i]
                    for rec in chunk:
                        rec["note"] = f"번역 완료 ({trans_res.engine} / `{trans_res.model}`)"
                    chunk_success = True
                    # 직전 페이지 번역 대사 마지막 8줄을 다음 묶음 문맥으로 유지
                    recent_lines = [
                        str(blk.get("translated", "")).strip()
                        for rec in chunk
                        for blk in rec["blocks"]
                        if str(blk.get("translated", "")).strip()
                    ]
                    if recent_lines:
                        prev_page_context = recent_lines[-8:]
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < 3:
                        time.sleep(3 * attempt)

            if not chunk_success:
                for rec in chunk:
                    try:
                        time.sleep(2)
                        single_blocks = [
                            {"id": b["id"], "text": b["original"], "bbox": b["bbox"]}
                            for b in rec["blocks"]
                        ]
                        single_res = translator.translate_blocks(
                            blocks=single_blocks,
                            image_path=str(rec["img_path"]),
                            save_output=False,
                            previous_context=prev_page_context if prev_page_context else None,
                        )
                        s_map = {tb.id: (tb.translated, tb.style) for tb in single_res.blocks}
                        for blk in rec["blocks"]:
                            if blk["id"] in s_map:
                                blk["translated"], blk["style"] = s_map[blk["id"]]
                        recent_lines = [
                            str(blk.get("translated", "")).strip()
                            for blk in rec["blocks"]
                            if str(blk.get("translated", "")).strip()
                        ]
                        if recent_lines:
                            prev_page_context = recent_lines[-8:]
                        rec["note"] = f"개별 재시도 번역 완료 ({single_res.engine} / `{single_res.model}`)"
                    except Exception as exc2:
                        rec["note"] = f"번역 오류 → 원문 유지 (`{exc2 or last_err}`)"

            if c_idx < num_chunks:
                time.sleep(1.5)
    else:
        for rec in page_records:
            rec["note"] = "번역 건너뜀(수동 모드)"

    # Phase C (85% ~ 100%): 전 페이지 한국어 식자 + 페이지별 상태 저장 + ZIP 생성
    pages_state: List[dict] = []
    for rec in page_records:
        idx = rec["idx"]
        img_path = rec["img_path"]
        progress(0.85 + 0.13 * (idx - 1) / total, desc=f"[3/3 한국어 식자 {idx}/{total}] {img_path.name}")

        if rec["error"]:
            logs.append(f"- **[{idx}/{total}] `{img_path.name}`**: 오류 발생 (`{rec['error']}`)")
            continue

        try:
            # 번역 직후 근접 동일/유사 대사 중복 블록 자동 삭제
            if rec["blocks"]:
                rec["blocks"] = deduplicate_translated_blocks(
                    rec["blocks"],
                    cleaned_image_path=rec["cleaned_path"],
                )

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
            if auto_ai_replace and rec["blocks"]:
                _orig_img = _imread_unicode(img_path)
                _oh, _ow = _orig_img.shape[:2]
                for blk in rec["blocks"]:
                    if should_auto_ai_replace(blk, _ow, _oh):
                        try:
                            ai_res = replace_box_with_gemini_image(
                                orig_image_path=img_path,
                                cleaned_image_path=rec["cleaned_path"],
                                bbox=blk["bbox"],
                                translated_text=blk.get("translated", ""),
                                box_id=int(blk["id"]),
                                api_key=(gemini_api_key or "").strip() or None,
                                model=(image_edit_model or DEFAULT_IMAGE_EDIT_MODEL).strip(),
                            )
                            blk["ai_replaced"] = True
                            blk["ai_backup_path"] = ai_res["backup_path"]
                            blk["ai_crop_rect"] = ai_res["crop_rect"]
                        except Exception as ai_exc:
                            print(f"[AI REPLACE] 배치 자동 교체 건너뜀 (p{idx}/id={blk['id']}): {ai_exc}")

            eff_orig_path: str | Path = img_path
            margin_res = apply_margin_layout_and_padding(
                cleaned_image_path=rec["cleaned_path"],
                blocks=rec["blocks"],
                separate_margins=bool(separate_margins),
                remove_margins=bool(remove_margins),
                side_margin_layout=str(side_margin_layout or "vertical"),
            )
            if margin_res.get("padded"):
                tp, bp, lp, rp = margin_res["pads"]
                _orig_b = _imread_unicode(img_path)
                _padded_o = cv2.copyMakeBorder(
                    _orig_b, tp, bp, lp, rp, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )
                eff_orig_path = rec["page_dir"] / "orig_padded.png"
                _imwrite_unicode(eff_orig_path, _padded_o)

            t_res = typesetter.render(
                cleaned_image_path=rec["cleaned_path"],
                blocks=rec["blocks"],
                output_path=final_path,
                save_output=True,
                original_image_path=eff_orig_path,
                preserve_original_color=bool(preserve_original_color),
            )
            for blk in rec["blocks"]:
                bid = int(blk["id"])
                if t_res.block_font_sizes and bid in t_res.block_font_sizes:
                    blk["rendered_font_size"] = t_res.block_font_sizes[bid]
                if t_res.block_styles and bid in t_res.block_styles:
                    blk.update(t_res.block_styles[bid])
            # 추출된 색상·외곽선 메타데이터까지 포함해 JSON 갱신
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
            pages_state.append(
                {
                    "index": idx,
                    "filename": img_path.name,
                    "orig_image_path": str(eff_orig_path),
                    "page_dir": str(rec["page_dir"]),
                    "cleaned_path": str(rec["cleaned_path"]),
                    "final_path": str(final_path),
                    "final_name": rec["final_name"],
                    "blocks": rec["blocks"],
                    "note": rec["note"],
                }
            )
            logs.append(
                f"- **[{idx}/{total}] `{img_path.name}`**: 말풍선 {len(rec['blocks'])}개 완료 ({rec['note']})"
            )
        except Exception as exc:
            logs.append(f"- **[{idx}/{total}] `{img_path.name}`**: 식자 오류 (`{exc}`)")

    progress(0.99, desc="ZIP 파일 생성 중...")
    zip_result = _build_batch_zip(pages_state, zip_path)
    gallery_items = _build_gallery_from_pages(pages_state)

    with _STORE_LOCK:
        _SESSION_STORE.setdefault(sid, {})["batch"] = {
            "pages": pages_state,
            "zip_path": str(zip_path),
            "font_path": font_path,
            "style_fonts": style_fonts_map,
            "font_scale": float(font_scale),
            "stroke_width": int(stroke_width),
            "max_font_size": int(max_font_size),
            "gemini_api_key": (gemini_api_key or "").strip() or None,
            "image_edit_model": (image_edit_model or DEFAULT_IMAGE_EDIT_MODEL).strip(),
        }

    if pages_state:
        choices = [_page_choice_label(p, len(pages_state)) for p in pages_state]
        first_preview = _load_rgb_image(pages_state[0]["final_path"])
        first_rows = _blocks_to_editor_rows(pages_state[0]["blocks"])
        dropdown_update = gr.update(choices=choices, value=choices[0])
        first_editor_html = _build_editor_iframe_html(
            pages_state[0]["cleaned_path"],
            pages_state[0]["blocks"],
            font_path,
            mode="batch",
            session_id=sid,
            page_index=0,
        )
    else:
        first_preview = None
        first_rows = []
        dropdown_update = gr.update(choices=[], value=None)
        first_editor_html = _build_editor_iframe_html(None, [], font_path, mode="batch", session_id=sid, page_index=0)

    summary_md = (
        f"### 일괄 역식 완료 ({len(pages_state)}/{total}장 성공)\n"
        "아래 **페이지별 편집기(표 / 마우스 편집기)**에서 원하는 페이지를 골라 대사·위치·폰트를 수정하고 1초 만에 다시 식자할 수 있습니다.\n\n"
        + "\n".join(logs)
    )
    return (
        gallery_items,
        zip_result,
        summary_md,
        sid,
        pages_state,
        0,
        dropdown_update,
        first_preview,
        first_rows,
        first_editor_html,
    )


def _select_batch_page_by_index(
    pages_state: List[dict],
    page_idx: int,
    font_path: Optional[str],
    session_id: Optional[str],
):
    if not pages_state:
        return 0, gr.update(choices=[], value=None), None, [], _build_editor_iframe_html(None, [], font_path, "batch", session_id or "", 0)
    idx = max(0, min(len(pages_state) - 1, int(page_idx)))
    page = pages_state[idx]
    choices = [_page_choice_label(p, len(pages_state)) for p in pages_state]
    preview = _load_rgb_image(page["final_path"])
    rows = _blocks_to_editor_rows(page["blocks"])
    editor_html = _build_editor_iframe_html(
        page["cleaned_path"],
        page["blocks"],
        font_path,
        mode="batch",
        session_id=session_id or "",
        page_index=idx,
    )
    return idx, gr.update(choices=choices, value=choices[idx]), preview, rows, editor_html


def on_batch_gallery_select(evt: gr.SelectData, pages_state: List[dict], font_path: Optional[str], session_id: Optional[str]):
    return _select_batch_page_by_index(pages_state, evt.index, font_path, session_id)


def on_batch_dropdown_change(selected_label: Optional[str], pages_state: List[dict], font_path: Optional[str], session_id: Optional[str]):
    if not pages_state or not selected_label:
        return 0, gr.update(), None, [], _build_editor_iframe_html(None, [], font_path, "batch", session_id or "", 0)
    choices = [_page_choice_label(p, len(pages_state)) for p in pages_state]
    idx = choices.index(selected_label) if selected_label in choices else 0
    return _select_batch_page_by_index(pages_state, idx, font_path, session_id)


def on_batch_prev_page(current_idx: int, pages_state: List[dict], font_path: Optional[str], session_id: Optional[str]):
    return _select_batch_page_by_index(pages_state, current_idx - 1, font_path, session_id)


def on_batch_next_page(current_idx: int, pages_state: List[dict], font_path: Optional[str], session_id: Optional[str]):
    return _select_batch_page_by_index(pages_state, current_idx + 1, font_path, session_id)


def retypeset_current_batch_page(
    table_data: Any,
    pages_state: List[dict],
    current_idx: int,
    session_id: Optional[str],
    font_path: Optional[str],
    font_scale: float,
    stroke_width: int,
    max_font_size: int,
):
    """저장된 `cleaned.png` 위에 현재 선택된 페이지만 1초 만에 다시 식자하고 갤러리·ZIP·마우스편집기를 즉시 갱신합니다."""
    if not pages_state or current_idx < 0 or current_idx >= len(pages_state):
        return pages_state, [], None, None, "먼저 일괄 역식을 실행해 주세요.", _build_editor_iframe_html(None, [], font_path, "batch")

    _, session_dir = _ensure_session_dir(session_id)
    page = dict(pages_state[current_idx])
    rows = _normalize_table_rows(table_data)

    edited_map: dict[int, Tuple[str, int]] = {}
    for row in rows:
        if len(row) >= 3:
            try:
                bid = int(row[0])
                new_text = str(row[2]) if row[2] is not None else ""
                new_fs = int(row[3]) if (len(row) >= 4 and str(row[3]).strip() != "") else 0
                edited_map[bid] = (new_text, max(0, new_fs))
            except (ValueError, TypeError):
                continue

    updated_blocks: List[dict] = []
    for blk in page["blocks"]:
        b_copy = dict(blk)
        bid = int(b_copy["id"])
        if bid in edited_map:
            b_copy["translated"], b_copy["font_size"] = edited_map[bid]
        updated_blocks.append(b_copy)

    page["blocks"] = updated_blocks
    final_path = Path(page["final_path"])

    typesetter = MangaTypesetter(
        font_path=font_path if font_path else None,
        font_scale=float(font_scale),
        stroke_width=int(stroke_width),
        max_font_size=int(max_font_size),
    )
    t_res = typesetter.render(
        cleaned_image_path=page["cleaned_path"],
        blocks=updated_blocks,
        output_path=final_path,
        save_output=True,
    )
    if t_res.block_font_sizes:
        for blk in updated_blocks:
            bid = int(blk["id"])
            if bid in t_res.block_font_sizes:
                blk["rendered_font_size"] = t_res.block_font_sizes[bid]

    new_pages_state = list(pages_state)
    new_pages_state[current_idx] = page
    zip_path = session_dir / "batch_translated.zip"
    zip_result = _build_batch_zip(new_pages_state, zip_path)
    gallery_items = _build_gallery_from_pages(new_pages_state)
    preview_rgb = _bgr_to_rgb(t_res.final_image_bgr)
    editor_html = _build_editor_iframe_html(
        page["cleaned_path"],
        updated_blocks,
        font_path,
        mode="batch",
        session_id=session_id or "",
        page_index=current_idx,
    )

    with _STORE_LOCK:
        _SESSION_STORE.setdefault(session_id or "", {})["batch"] = {
            "pages": new_pages_state,
            "zip_path": str(zip_path),
            "font_path": font_path,
            "font_scale": float(font_scale),
            "stroke_width": int(stroke_width),
            "max_font_size": int(max_font_size),
        }

    msg = (
        f"**[{page['index']}/{len(new_pages_state)}] `{page['filename']}` 재식자 완료!** "
        f"(식자된 말풍선 {t_res.rendered_count}개 · 폰트: `{Path(t_res.font_path or '').name}` · ZIP 자동 갱신됨)"
    )
    return new_pages_state, gallery_items, preview_rgb, zip_result, msg, editor_html


def refresh_batch_from_store(
    pages_state: List[dict],
    current_idx: int,
    session_id: Optional[str],
    font_path: Optional[str],
):
    """POST /api/editor/save 로 서버에 저장된 일괄 페이지 최신 결과를 Gradio UI에 즉시 동기화합니다."""
    with _STORE_LOCK:
        entry = _SESSION_STORE.get(session_id or "", {}).get("batch")
    if not entry or not entry.get("pages"):
        return pages_state, [], None, [], None, "저장된 마우스 편집 내용이 없습니다.", _build_editor_iframe_html(None, [], font_path, "batch", session_id or "", 0)

    latest_pages = list(entry["pages"])
    idx = max(0, min(len(latest_pages) - 1, int(current_idx)))
    page = latest_pages[idx]
    zip_path = entry.get("zip_path")
    f_path = entry.get("font_path") or font_path

    return (
        latest_pages,
        _build_gallery_from_pages(latest_pages),
        _load_rgb_image(page["final_path"]),
        _blocks_to_editor_rows(page["blocks"]),
        str(zip_path) if (zip_path and Path(zip_path).is_file()) else None,
        f"**[{page['index']}/{len(latest_pages)}] `{page['filename']}` 마우스 편집 결과 반영 완료!** (갤러리·표·ZIP 최신화됨)",
        _build_editor_iframe_html(page["cleaned_path"], page["blocks"], f_path, mode="batch", session_id=session_id or "", page_index=idx),
    )


# ==============================================================================
# Gradio UI 레이아웃 구성
# ==============================================================================
def build_ui() -> gr.Blocks:
    # 최초 실행 시 만화 전용 무료 한국어 폰트 3종을 fonts/에 자동 다운로드 (오프라인 시 폴백)
    available_fonts = list_available_korean_fonts(auto_download=True)
    font_choices = [(Path(p).name, p) for p in available_fonts]
    default_font = available_fonts[0] if available_fonts else None
    default_style_fonts = resolve_style_fonts(DEFAULT_FONTS_DIR)

    sample_file = DEFAULT_SAMPLES_DIR / "test.png"
    has_env_gemini_key = _is_configured_gemini_key(os.getenv("GEMINI_API_KEY"))

    with gr.Blocks(title="NAZUNA v4.0.0 — Manga Auto Studio") as demo:
        state_session_id = gr.State(value=None)
        state_cleaned_path = gr.State(value=None)
        state_blocks_meta = gr.State(value=[])
        state_batch_pages = gr.State(value=[])
        state_batch_page_idx = gr.State(value=0)

        gpu_label = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "GPU: CPU 모드"
        api_label = "API: 연결됨 (.env)" if has_env_gemini_key else "API: 키 입력 필요"
        gr.HTML(
            f"""
            <div class="manga-header-bar">
              <div class="manga-header-title" style="flex-direction:column; align-items:flex-start; gap:3px;">
                <div style="display:flex; align-items:baseline; gap:10px; flex-wrap:wrap;">
                  <h1 style="font-size:30px; letter-spacing:0.06em;">NAZUNA</h1>
                  <span class="manga-badge dark" style="font-size:11px; padding:2px 8px;">v4.0.0</span>
                  <span class="manga-header-sub" style="text-transform:none; color:#444444; font-size:12.5px;">일본어 만화 자동 역식 스튜디오</span>
                </div>
                <span class="manga-header-sub" style="text-transform:none; letter-spacing:0.02em; font-weight:500; color:#555555;">
                  <b style="color:#111111; font-weight:900;">N</b>eural
                  <b style="color:#111111; font-weight:900;">A</b>uto
                  <b style="color:#111111; font-weight:900;">Z</b>one
                  <b style="color:#111111; font-weight:900;">U</b>nderstanding &amp;
                  <b style="color:#111111; font-weight:900;">N</b>arrative
                  <b style="color:#111111; font-weight:900;">A</b>dapter
                </span>
              </div>
              <div class="manga-header-badges">
                <span class="manga-badge dark">{html.escape(gpu_label)}</span>
                <span class="manga-badge">{html.escape(api_label)}</span>
              </div>
            </div>
            """
        )

        # ---------------- 원클릭 상황별 프리셋 바 (설정 밖 한 줄 배치) ----------------
        with gr.Row(elem_classes=["preset-bar"]):
            preset_bw_btn = gr.Button("흑백 만화 기본", size="sm")
            preset_color_btn = gr.Button("컬러 만화/표지", size="sm")
            preset_precise_btn = gr.Button("작은 대사 정밀 탐지", size="sm")
            preset_tankobon_btn = gr.Button("단행본 깔끔 모드", size="sm")

        # ---------------- 상단 공통 설정 (기본값 닫힘 · 3개 탭 슬림 구성) ----------------
        with gr.Accordion("공통 설정 (번역·API · 폰트·여백 · 탐지·고급)", open=False):
            with gr.Tabs():
                with gr.Tab("1) 번역·API·용어집"):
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
                            label="본인 Gemini API Key (Google AI Studio 발급 — 서버 미저장)",
                            placeholder=(
                                "서버 .env 키가 설정되어 있습니다 (본인 키 입력 시 우선 적용)"
                                if has_env_gemini_key
                                else "Google AI Studio API 키를 붙여넣으세요 (https://aistudio.google.com/apikey)"
                            ),
                            type="password",
                        )
                    with gr.Row():
                        gemini_model_box = gr.Textbox(label="Gemini 모델명", value=DEFAULT_GEMINI_MODEL)
                        ollama_model_box = gr.Textbox(
                            label="Ollama 모델명",
                            value="gemma4:12b",
                            placeholder="gemma4:12b",
                        )
                        ollama_url_box = gr.Textbox(label="Ollama API URL", value=DEFAULT_OLLAMA_URL)
                    with gr.Row():
                        use_vision_chk = gr.Checkbox(
                            value=True,
                            label="비전(Vision) 문맥 번역 (Gemini 전용)",
                        )
                    glossary_box = gr.Textbox(
                        label="용어집 / 말투 메모 (glossary.txt 자동 저장 · 앱 재시작 후에도 유지)",
                        value=load_glossary_file(),
                        placeholder="나나쿠사 나즈나: 여주, 털털하고 장난스러운 반말 / 야모리 코우: 남주, 나즈나를 '나즈나 씨'로 호칭 / 아사이 아키라: 소꿉친구, 편한 반말",
                        lines=2,
                    )

                with gr.Tab("2) 폰트·여백·식자"):
                    with gr.Row():
                        font_dropdown = gr.Dropdown(
                            choices=font_choices,
                            value=default_style_fonts.get("dialogue", default_font),
                            label="일반 대사(dialogue) 기본 폰트",
                        )
                        font_shout_dropdown = gr.Dropdown(
                            choices=font_choices,
                            value=default_style_fonts.get("shout", default_font),
                            label="외침/강조(shout) 폰트",
                        )
                        font_sfx_heavy_dropdown = gr.Dropdown(
                            choices=font_choices,
                            value=default_style_fonts.get("sfx_heavy", default_font),
                            label="강한 효과음(sfx_heavy) 폰트",
                        )
                        font_sfx_soft_dropdown = gr.Dropdown(
                            choices=font_choices,
                            value=default_style_fonts.get("sfx_soft", default_font),
                            label="가벼운 효과음(sfx_soft) 폰트",
                        )
                        font_title_dropdown = gr.Dropdown(
                            choices=font_choices,
                            value=default_style_fonts.get("title", default_font),
                            label="제목/나레이션(title) 폰트",
                        )
                    with gr.Row():
                        side_margin_layout_radio = gr.Radio(
                            choices=[
                                ("세로쓰기(추천)", "vertical"),
                                ("좁은 가로쓰기", "horizontal"),
                                ("90도 회전", "vertical_90"),
                            ],
                            value="vertical",
                            label="좌·우측 여백 문구 배치 방식",
                        )
                        separate_margins_chk = gr.Checkbox(
                            value=True,
                            label="4방향(상·하·좌·우) 외곽 여백 문구 분리 배치",
                        )
                        remove_margins_chk = gr.Checkbox(
                            value=False,
                            label="외곽 여백 문구 아예 지우기 (단행본 모드)",
                        )
                        preserve_color_chk = gr.Checkbox(
                            value=True,
                            label="원본 글자 색상 자동 유지",
                        )
                    with gr.Row():
                        font_scale_slider = gr.Slider(
                            minimum=0.8,
                            maximum=1.3,
                            value=1.0,
                            step=0.05,
                            label="전체 폰트 크기 배율 (페이지 균일화 기준)",
                        )
                        stroke_slider = gr.Slider(minimum=0, maximum=6, value=2, step=1, label="외곽선 두께 (px)")
                        max_font_slider = gr.Slider(minimum=20, maximum=60, value=40, step=2, label="최대 폰트 상한 (px)")

                with gr.Tab("3) 탐지·고급 옵션"):
                    with gr.Row():
                        text_free_mode_radio = gr.Radio(
                            choices=[
                                ("제외", "exclude"),
                                ("독백·나레이션만(추천)", "smart"),
                                ("전체 포함", "all"),
                            ],
                            value="smart",
                            label="말풍선 밖 텍스트(text_free)",
                        )
                        image_edit_model_box = gr.Textbox(
                            label="이미지 편집 AI 모델 (제목/효과음 교체용)",
                            value=DEFAULT_IMAGE_EDIT_MODEL,
                        )
                    with gr.Row():
                        skip_sfx_chk = gr.Checkbox(
                            value=True,
                            label="아주 작은 텍스트 제외",
                        )
                        skip_punct_chk = gr.Checkbox(
                            value=True,
                            label="단순 부호만 제외 (..., !?)",
                        )
                        force_lama_chk = gr.Checkbox(
                            value=False,
                            label="모든 영역 LaMa 강제 실행",
                        )
                        auto_ai_replace_chk = gr.Checkbox(
                            value=False,
                            label="큰 제목/효과음 자동 AI 교체 (비용·속도 주의)",
                        )
                    with gr.Row():
                        conf_slider = gr.Slider(minimum=0.1, maximum=0.9, value=0.35, step=0.01, label="RT-DETR 탐지 임계값")
                        min_box_ratio_slider = gr.Slider(
                            minimum=0.0,
                            maximum=4.0,
                            value=1.2,
                            step=0.1,
                            label="최소 박스 높이 (%)",
                        )

        # ---------------- 메인 기능 탭 ----------------
        with gr.Tabs():
            # ==================== 탭 A: 여러 장 일괄 역식 + 페이지별 빠른 편집 ====================
            with gr.Tab("여러 장 일괄 역식 & 페이지별 편집 (Batch)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_files = gr.File(
                            label="일본어 만화 이미지 여러 장 또는 .zip 파일 업로드",
                            file_count="multiple",
                            file_types=["image", ".zip"],
                            type="filepath",
                        )
                        batch_run_btn = gr.Button("선택한 파일 전체 일괄 역식 실행", variant="primary", size="lg")
                        batch_zip_download = gr.File(label="전체 결과 ZIP 다운로드 (수정본 자동 반영)")
                        batch_status_md = gr.Markdown(
                            "여러 장의 이미지 또는 `.zip` 파일을 올리고 일괄 역식을 실행해 주세요.",
                            elem_classes=["batch-log-box"],
                        )

                    with gr.Column(scale=2):
                        batch_gallery = gr.Gallery(
                            label="결과 갤러리 (썸네일을 클릭하면 아래 편집기에서 바로 수정할 수 있습니다)",
                            columns=4,
                            height=420,
                            object_fit="contain",
                        )

                gr.Markdown("---\n### 페이지별 빠른 편집 & 마우스 인터랙티브 편집기 (OCR·번역 재호출 없음)")
                with gr.Row():
                    batch_prev_btn = gr.Button("◀ 이전 페이지", scale=1)
                    batch_page_dropdown = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="편집할 페이지 선택",
                        scale=3,
                    )
                    batch_next_btn = gr.Button("다음 페이지 ▶", scale=1)

                batch_edit_status_md = gr.Markdown(
                    "아래 **마우스 편집기**에서 박스를 드래그/크기조절/더블클릭 수정하거나, **표 편집기**에서 대사를 고쳐 1초 만에 다시 식자할 수 있습니다."
                )

                with gr.Tabs():
                    with gr.Tab("마우스 인터랙티브 편집기 (드래그·크기·폰트 조절)"):
                        batch_refresh_btn = gr.Button(
                            "편집 결과 새로고침 (저장 후 자동 실행 · 수동 클릭도 가능)",
                            elem_id="btn_refresh_batch_editor",
                            variant="secondary",
                        )
                        batch_canvas_html = gr.HTML(
                            value=_build_editor_iframe_html(None, [], default_font, mode="batch")
                        )

                    with gr.Tab("표 편집기 & 최종 결과 미리보기"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                batch_page_preview = gr.Image(
                                    label="현재 선택된 페이지 최종 역식본",
                                    height=620,
                                )
                            with gr.Column(scale=1):
                                batch_page_table = gr.Dataframe(
                                    headers=["순서(ID)", "일본어 원문", "한국어 번역문 (비우면 식자 제외)", "폰트 크기(0=자동)"],
                                    datatype=["number", "str", "str", "number"],
                                    interactive=True,
                                    label="현재 페이지 대사 편집 표 (더블클릭으로 수정)",
                                )
                                batch_retypeset_btn = gr.Button(
                                    "현재 페이지 다시 식자하기 (폰트·배율·대사 1초 반영)",
                                    variant="primary",
                                )

            # ==================== 탭 B: 단일 이미지 정밀 편집 ====================
            with gr.Tab("단일 이미지 역식 & 디버그 비교"):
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
                            with gr.Tab("디버그 박스 (1단계 RT-DETR)"):
                                debug_output = gr.Image(label="파란색=말풍선 / 빨간색=대사 / 노란색=외부텍스트", height=540)
                            with gr.Tab("텍스트 마스크"):
                                mask_output = gr.Image(label="인페인팅용 이진 마스크", height=540)

                        download_file = gr.File(label="최종 역식본 다운로드 (final_translated.png)")

                gr.Markdown("### 대사 확인 및 수동 수정 (마우스 편집기 또는 표에서 수정 가능)")
                with gr.Tabs():
                    with gr.Tab("마우스 인터랙티브 편집기 (드래그·크기·폰트 조절)"):
                        single_refresh_btn = gr.Button(
                            "편집 결과 새로고침 (저장 후 자동 실행 · 수동 클릭도 가능)",
                            elem_id="btn_refresh_single_editor",
                            variant="secondary",
                        )
                        single_canvas_html = gr.HTML(
                            value=_build_editor_iframe_html(None, [], default_font, mode="single")
                        )
                    with gr.Tab("표 편집기 & JSON"):
                        with gr.Row():
                            with gr.Column(scale=2):
                                dialogue_table = gr.Dataframe(
                                    headers=["순서(ID)", "일본어 원문", "한국어 번역문 (비우면 식자 제외)", "폰트 크기(0=자동)"],
                                    datatype=["number", "str", "str", "number"],
                                    interactive=True,
                                    label="말풍선별 대사 목록",
                                )
                                retypeset_btn = gr.Button("수정된 대사·폰트로 다시 식자하기 (초고속 반영)", variant="secondary")
                            with gr.Column(scale=1):
                                json_output = gr.Code(label="translated_result.json 미리보기", language="json")

        # ---------------- 이벤트 바인딩 ----------------
        glossary_box.blur(fn=lambda txt: save_glossary_file(txt) and None, inputs=[glossary_box], outputs=[])

        # 원클릭 상황별 프리셋 버튼 바인딩
        preset_bw_btn.click(
            fn=lambda: ("smart", "vertical", True, False, True, True, True, False, True, False, 1.0, 2, 40, 0.35, 1.2),
            inputs=[],
            outputs=[
                text_free_mode_radio,
                side_margin_layout_radio,
                separate_margins_chk,
                remove_margins_chk,
                use_vision_chk,
                skip_sfx_chk,
                skip_punct_chk,
                force_lama_chk,
                preserve_color_chk,
                auto_ai_replace_chk,
                font_scale_slider,
                stroke_slider,
                max_font_slider,
                conf_slider,
                min_box_ratio_slider,
            ],
        )
        preset_color_btn.click(
            fn=lambda: (True, True),
            inputs=[],
            outputs=[force_lama_chk, preserve_color_chk],
        )
        preset_precise_btn.click(
            fn=lambda: (0.28, 0.9),
            inputs=[],
            outputs=[conf_slider, min_box_ratio_slider],
        )
        preset_tankobon_btn.click(
            fn=lambda: True,
            inputs=[],
            outputs=[remove_margins_chk],
        )

        shared_settings = [
            engine_radio,
            gemini_key_box,
            gemini_model_box,
            ollama_model_box,
            ollama_url_box,
            glossary_box,
            use_vision_chk,
            text_free_mode_radio,
            skip_sfx_chk,
            skip_punct_chk,
            min_box_ratio_slider,
            font_dropdown,
            font_scale_slider,
            stroke_slider,
            max_font_slider,
            conf_slider,
            force_lama_chk,
            preserve_color_chk,
            font_shout_dropdown,
            font_sfx_heavy_dropdown,
            font_sfx_soft_dropdown,
            font_title_dropdown,
            auto_ai_replace_chk,
            image_edit_model_box,
            separate_margins_chk,
            remove_margins_chk,
            side_margin_layout_radio,
        ]

        # Batch 실행
        batch_run_btn.click(
            fn=run_batch_pipeline,
            inputs=[batch_files, state_session_id, *shared_settings],
            outputs=[
                batch_gallery,
                batch_zip_download,
                batch_status_md,
                state_session_id,
                state_batch_pages,
                state_batch_page_idx,
                batch_page_dropdown,
                batch_page_preview,
                batch_page_table,
                batch_canvas_html,
            ],
        )

        # Batch 페이지 탐색 (갤러리 클릭 / 드롭다운 / 이전·다음 버튼)
        batch_gallery.select(
            fn=on_batch_gallery_select,
            inputs=[state_batch_pages, font_dropdown, state_session_id],
            outputs=[state_batch_page_idx, batch_page_dropdown, batch_page_preview, batch_page_table, batch_canvas_html],
        )
        batch_page_dropdown.change(
            fn=on_batch_dropdown_change,
            inputs=[batch_page_dropdown, state_batch_pages, font_dropdown, state_session_id],
            outputs=[state_batch_page_idx, batch_page_dropdown, batch_page_preview, batch_page_table, batch_canvas_html],
        )
        batch_prev_btn.click(
            fn=on_batch_prev_page,
            inputs=[state_batch_page_idx, state_batch_pages, font_dropdown, state_session_id],
            outputs=[state_batch_page_idx, batch_page_dropdown, batch_page_preview, batch_page_table, batch_canvas_html],
        )
        batch_next_btn.click(
            fn=on_batch_next_page,
            inputs=[state_batch_page_idx, state_batch_pages, font_dropdown, state_session_id],
            outputs=[state_batch_page_idx, batch_page_dropdown, batch_page_preview, batch_page_table, batch_canvas_html],
        )

        # Batch 현재 페이지 1초 재식자 (표 기반)
        batch_retypeset_btn.click(
            fn=retypeset_current_batch_page,
            inputs=[
                batch_page_table,
                state_batch_pages,
                state_batch_page_idx,
                state_session_id,
                font_dropdown,
                font_scale_slider,
                stroke_slider,
                max_font_slider,
            ],
            outputs=[
                state_batch_pages,
                batch_gallery,
                batch_page_preview,
                batch_zip_download,
                batch_edit_status_md,
                batch_canvas_html,
            ],
        )

        # Batch 마우스 편집 저장 후 UI 동기화 (POST /api/editor/save -> 자동 클릭)
        batch_refresh_btn.click(
            fn=refresh_batch_from_store,
            inputs=[state_batch_pages, state_batch_page_idx, state_session_id, font_dropdown],
            outputs=[
                state_batch_pages,
                batch_gallery,
                batch_page_preview,
                batch_page_table,
                batch_zip_download,
                batch_edit_status_md,
                batch_canvas_html,
            ],
        )

        # 단일 이미지 실행 및 재식자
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
                single_canvas_html,
            ],
        )

        retypeset_btn.click(
            fn=retypeset_single_from_table,
            inputs=[
                dialogue_table,
                state_session_id,
                state_cleaned_path,
                state_blocks_meta,
                font_dropdown,
                font_scale_slider,
                stroke_slider,
                max_font_slider,
            ],
            outputs=[
                final_output,
                json_output,
                download_file,
                status_md,
                state_blocks_meta,
                single_canvas_html,
            ],
        )

        # 단일 모드 마우스 편집 저장 후 UI 동기화
        single_refresh_btn.click(
            fn=refresh_single_from_store,
            inputs=[state_session_id, state_cleaned_path, state_blocks_meta, font_dropdown],
            outputs=[
                final_output,
                dialogue_table,
                json_output,
                download_file,
                status_md,
                state_blocks_meta,
                single_canvas_html,
            ],
        )

    return demo


def create_fastapi_app(demo: gr.Blocks) -> FastAPI:
    """
    FastAPI 앱에 `/static` 정적 경로 및 `POST /api/editor/*` 엔드포인트를 등록하고 Gradio UI를 루트(`/`)에 마운트합니다.
    """
    api = FastAPI(title="NAZUNA v4.0.0 — Manga Auto Studio API")
    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @api.post("/api/editor/save")
    def save_editor_changes(req: EditorSaveRequest):
        print(
            f"[EDITOR SAVE] session={req.session_id}, mode={req.mode}, "
            f"page={req.page_index}, boxes={len(req.boxes)}개 수신 완료"
        )

        with _STORE_LOCK:
            sess = _SESSION_STORE.get(req.session_id)
            if not sess:
                raise HTTPException(status_code=404, detail="세션 정보를 찾을 수 없습니다. 역식을 먼저 실행해 주세요.")

            if req.mode == "single":
                entry = sess.get("single")
                if not entry:
                    raise HTTPException(status_code=404, detail="단일 페이지 데이터가 없습니다.")
                cleaned_path = entry["cleaned_path"]
                final_path = Path(entry["final_path"])
                font_path = entry.get("font_path")
                font_scale = float(entry.get("font_scale", 1.0))
                stroke_width = int(entry.get("stroke_width", 2))
                max_font_size = int(entry.get("max_font_size", 40))
            else:
                b_entry = sess.get("batch")
                if not b_entry or not b_entry.get("pages"):
                    raise HTTPException(status_code=404, detail="일괄 처리 페이지 데이터가 없습니다.")
                pages = b_entry["pages"]
                if req.page_index < 0 or req.page_index >= len(pages):
                    raise HTTPException(status_code=400, detail=f"잘못된 페이지 인덱스: {req.page_index}")
                target_page = pages[req.page_index]
                cleaned_path = target_page["cleaned_path"]
                final_path = Path(target_page["final_path"])
                font_path = b_entry.get("font_path")
                font_scale = float(b_entry.get("font_scale", 1.0))
                stroke_width = int(b_entry.get("stroke_width", 2))
                max_font_size = int(b_entry.get("max_font_size", 40))

        # 사용자가 마우스로 조정한 좌표·폰트 크기 그대로 고해상도 재식자
        typesetter = MangaTypesetter(
            font_path=font_path if font_path else None,
            font_scale=font_scale,
            stroke_width=stroke_width,
            max_font_size=max_font_size,
        )
        t_res = typesetter.render(
            cleaned_image_path=cleaned_path,
            blocks=req.boxes,
            output_path=final_path,
            save_output=True,
        )

        # 저장소 상태 및 ZIP 파일 즉시 갱신
        with _STORE_LOCK:
            if req.mode == "single":
                _SESSION_STORE[req.session_id]["single"]["blocks"] = req.boxes
                trans_json = final_path.parent / "translated_result.json"
                with open(trans_json, "w", encoding="utf-8") as f:
                    json.dump(
                        {"mode": "interactive_canvas_saved", "num_blocks": len(req.boxes), "translations": req.boxes},
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            else:
                b_entry = _SESSION_STORE[req.session_id]["batch"]
                page_obj = b_entry["pages"][req.page_index]
                page_obj["blocks"] = req.boxes
                trans_json = Path(page_obj.get("page_dir") or final_path.parent) / "translated_result.json"
                with open(trans_json, "w", encoding="utf-8") as f:
                    json.dump(
                        {"mode": "interactive_canvas_saved", "num_blocks": len(req.boxes), "translations": req.boxes},
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
                _build_batch_zip(b_entry["pages"], Path(b_entry["zip_path"]))

        print(f"[EDITOR SAVE] 고해상도 재식자 저장 완료 -> {final_path} ({t_res.rendered_count}개)")
        return {
            "ok": True,
            "rendered_count": t_res.rendered_count,
            "final_path": str(final_path),
            "message": "저장 완료!",
        }

    def _encode_cleaned_data_uri(cleaned_p: str | Path) -> str:
        bgr = _imread_unicode(cleaned_p)
        pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil_rgb.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    def _decode_data_uri_bytes(data_uri: str) -> bytes:
        raw = str(data_uri or "").strip()
        if "," in raw:
            raw = raw.split(",", 1)[1]
        return base64.b64decode(raw)

    @api.post("/api/editor/inpaint_patch")
    def inpaint_editor_patch(req: EditorInpaintPatchRequest):
        """
        편집기 수동 지우개 브러시 보정 API:
        - patch_mode="solid": 마스크 영역을 단색(흰색 또는 스포이드 추출색)으로 덮기
        - patch_mode="lama": 마스크 영역만 기존 MangaInpainter(LaMa)로 부분 재인페인팅
        - patch_mode="restore_image": Undo/Redo 시 이전 클린본 이미지로 복원
        """
        with _STORE_LOCK:
            sess = _SESSION_STORE.get(req.session_id)
            if not sess:
                raise HTTPException(status_code=404, detail="세션 정보를 찾을 수 없습니다.")
            if req.mode == "single":
                entry = sess.get("single")
                if not entry:
                    raise HTTPException(status_code=404, detail="단일 페이지 데이터가 없습니다.")
                cleaned_path = Path(entry["cleaned_path"])
                final_path = Path(entry["final_path"])
                blocks = list(entry["blocks"])
                font_path = entry.get("font_path")
                style_fonts = entry.get("style_fonts")
                font_scale = float(entry.get("font_scale", 1.0))
                stroke_width = int(entry.get("stroke_width", 2))
                max_font_size = int(entry.get("max_font_size", 40))
                zip_path = None
                all_pages = None
            else:
                b_entry = sess.get("batch")
                if not b_entry or not b_entry.get("pages"):
                    raise HTTPException(status_code=404, detail="일괄 페이지 데이터가 없습니다.")
                pages = b_entry["pages"]
                if req.page_index < 0 or req.page_index >= len(pages):
                    raise HTTPException(status_code=400, detail=f"잘못된 페이지 인덱스: {req.page_index}")
                page_obj = pages[req.page_index]
                cleaned_path = Path(page_obj["cleaned_path"])
                final_path = Path(page_obj["final_path"])
                blocks = list(page_obj["blocks"])
                font_path = b_entry.get("font_path")
                style_fonts = b_entry.get("style_fonts")
                font_scale = float(b_entry.get("font_scale", 1.0))
                stroke_width = int(b_entry.get("stroke_width", 2))
                max_font_size = int(b_entry.get("max_font_size", 40))
                zip_path = b_entry.get("zip_path")
                all_pages = pages

        if not cleaned_path.is_file():
            raise HTTPException(status_code=404, detail="클린본 이미지를 찾을 수 없습니다.")

        p_mode = str(req.patch_mode or "solid").strip().lower()
        cleaned_bgr = _imread_unicode(cleaned_path)

        if p_mode == "restore_image":
            if not req.image_data_uri:
                raise HTTPException(status_code=400, detail="복원할 image_data_uri가 비어 있습니다.")
            img_bytes = _decode_data_uri_bytes(req.image_data_uri)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            restored = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if restored is None:
                raise HTTPException(status_code=400, detail="복원 이미지 디코딩에 실패했습니다.")
            if restored.shape[:2] != cleaned_bgr.shape[:2]:
                restored = cv2.resize(
                    restored,
                    (cleaned_bgr.shape[1], cleaned_bgr.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            updated_bgr = restored
        else:
            if not req.mask_data_uri:
                raise HTTPException(status_code=400, detail="마스크 이미지(mask_data_uri)가 필요합니다.")
            mask_bytes = _decode_data_uri_bytes(req.mask_data_uri)
            mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8)
            mask_u8 = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
            if mask_u8 is None:
                raise HTTPException(status_code=400, detail="마스크 디코딩에 실패했습니다.")

            hex_s = str(req.fill_color or "#FFFFFF").strip().lstrip("#")
            if len(hex_s) == 6:
                try:
                    r_v, g_v, b_v = int(hex_s[0:2], 16), int(hex_s[2:4], 16), int(hex_s[4:6], 16)
                    fill_bgr = (b_v, g_v, r_v)
                except ValueError:
                    fill_bgr = (255, 255, 255)
            else:
                fill_bgr = (255, 255, 255)

            inpainter = _get_inpainter(force_lama=(p_mode == "lama"))
            updated_bgr = inpainter.inpaint_patch(
                image_bgr=cleaned_bgr,
                mask_u8=mask_u8,
                mode=("lama" if p_mode == "lama" else "solid"),
                fill_bgr=fill_bgr,
            )

        _imwrite_unicode(cleaned_path, updated_bgr)

        # 변경된 클린본 위에 기존 말풍선 재식자 및 배치 ZIP 즉시 갱신
        typesetter = MangaTypesetter(
            font_path=font_path if font_path else None,
            font_scale=font_scale,
            stroke_width=stroke_width,
            max_font_size=max_font_size,
            style_fonts=style_fonts,
        )
        typesetter.render(
            cleaned_image_path=cleaned_path,
            blocks=blocks,
            output_path=final_path,
            save_output=True,
        )
        if zip_path and all_pages:
            _build_batch_zip(all_pages, Path(zip_path))

        print(f"[EDITOR INPAINT PATCH] session={req.session_id}, mode={p_mode} 적용 완료 -> {cleaned_path}")
        return {
            "ok": True,
            "patch_mode": p_mode,
            "cleaned_data_uri": _encode_cleaned_data_uri(cleaned_path),
            "message": "브러시 보정 완료!",
        }

    @api.post("/api/editor/ai-replace")
    def ai_replace_editor_box(req: EditorAiReplaceRequest):
        with _STORE_LOCK:
            sess = _SESSION_STORE.get(req.session_id)
            if not sess:
                raise HTTPException(status_code=404, detail="세션 정보를 찾을 수 없습니다.")
            if req.mode == "single":
                entry = sess.get("single")
                if not entry:
                    raise HTTPException(status_code=404, detail="단일 페이지 데이터가 없습니다.")
                orig_path = entry.get("orig_image_path")
                cleaned_path = entry["cleaned_path"]
                final_path = Path(entry["final_path"])
                blocks = entry["blocks"]
                font_path = entry.get("font_path")
                style_fonts = entry.get("style_fonts")
                font_scale = float(entry.get("font_scale", 1.0))
                stroke_width = int(entry.get("stroke_width", 2))
                max_font_size = int(entry.get("max_font_size", 40))
                api_key = entry.get("gemini_api_key")
                img_model = entry.get("image_edit_model") or DEFAULT_IMAGE_EDIT_MODEL
                zip_path = None
                all_pages = None
            else:
                b_entry = sess.get("batch")
                if not b_entry or not b_entry.get("pages"):
                    raise HTTPException(status_code=404, detail="일괄 페이지 데이터가 없습니다.")
                pages = b_entry["pages"]
                if req.page_index < 0 or req.page_index >= len(pages):
                    raise HTTPException(status_code=400, detail=f"잘못된 페이지 인덱스: {req.page_index}")
                page_obj = pages[req.page_index]
                orig_path = page_obj.get("orig_image_path")
                cleaned_path = page_obj["cleaned_path"]
                final_path = Path(page_obj["final_path"])
                blocks = page_obj["blocks"]
                font_path = b_entry.get("font_path")
                style_fonts = b_entry.get("style_fonts")
                font_scale = float(b_entry.get("font_scale", 1.0))
                stroke_width = int(b_entry.get("stroke_width", 2))
                max_font_size = int(b_entry.get("max_font_size", 40))
                api_key = b_entry.get("gemini_api_key")
                img_model = b_entry.get("image_edit_model") or DEFAULT_IMAGE_EDIT_MODEL
                zip_path = b_entry.get("zip_path")
                all_pages = pages

            target_blk = next((b for b in blocks if int(b.get("id", -1)) == int(req.box_id)), None)
            if not target_blk:
                raise HTTPException(status_code=404, detail=f"박스 id={req.box_id}를 찾을 수 없습니다.")
            if not orig_path or not Path(orig_path).is_file():
                raise HTTPException(status_code=400, detail="원본 이미지 경로를 찾을 수 없어 AI 교체를 수행할 수 없습니다.")
            bbox = target_blk.get("bbox") or target_blk.get("typeset_box")
            tr_text = (req.translated_text if req.translated_text is not None else target_blk.get("translated", "")).strip()

        try:
            ai_res = replace_box_with_gemini_image(
                orig_image_path=orig_path,
                cleaned_image_path=cleaned_path,
                bbox=bbox,
                translated_text=tr_text,
                box_id=int(req.box_id),
                api_key=api_key,
                model=img_model,
                prompt_hint=req.prompt_hint,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        with _STORE_LOCK:
            target_blk["translated"] = tr_text
            target_blk["ai_replaced"] = True
            target_blk["ai_backup_path"] = ai_res["backup_path"]
            target_blk["ai_crop_rect"] = ai_res["crop_rect"]
            updated_blocks = list(blocks)

        typesetter = MangaTypesetter(
            font_path=font_path if font_path else None,
            font_scale=font_scale,
            stroke_width=stroke_width,
            max_font_size=max_font_size,
            style_fonts=style_fonts,
        )
        typesetter.render(
            cleaned_image_path=cleaned_path,
            blocks=updated_blocks,
            output_path=final_path,
            save_output=True,
        )
        if zip_path and all_pages:
            _build_batch_zip(all_pages, Path(zip_path))

        return {
            "ok": True,
            "model": ai_res["model"],
            "cleaned_data_uri": _encode_cleaned_data_uri(cleaned_path),
            "message": "AI 이미지 교체 완료!",
        }

    @api.post("/api/editor/ai-restore")
    def ai_restore_editor_box(req: EditorAiRestoreRequest):
        with _STORE_LOCK:
            sess = _SESSION_STORE.get(req.session_id)
            if not sess:
                raise HTTPException(status_code=404, detail="세션 정보를 찾을 수 없습니다.")
            if req.mode == "single":
                entry = sess.get("single")
                if not entry:
                    raise HTTPException(status_code=404, detail="단일 페이지 데이터가 없습니다.")
                cleaned_path = entry["cleaned_path"]
                final_path = Path(entry["final_path"])
                blocks = entry["blocks"]
                font_path = entry.get("font_path")
                style_fonts = entry.get("style_fonts")
                font_scale = float(entry.get("font_scale", 1.0))
                stroke_width = int(entry.get("stroke_width", 2))
                max_font_size = int(entry.get("max_font_size", 40))
                zip_path = None
                all_pages = None
            else:
                b_entry = sess.get("batch")
                if not b_entry or not b_entry.get("pages"):
                    raise HTTPException(status_code=404, detail="일괄 페이지 데이터가 없습니다.")
                pages = b_entry["pages"]
                page_obj = pages[req.page_index]
                cleaned_path = page_obj["cleaned_path"]
                final_path = Path(page_obj["final_path"])
                blocks = page_obj["blocks"]
                font_path = b_entry.get("font_path")
                style_fonts = b_entry.get("style_fonts")
                font_scale = float(b_entry.get("font_scale", 1.0))
                stroke_width = int(b_entry.get("stroke_width", 2))
                max_font_size = int(b_entry.get("max_font_size", 40))
                zip_path = b_entry.get("zip_path")
                all_pages = pages

            target_blk = next((b for b in blocks if int(b.get("id", -1)) == int(req.box_id)), None)
            if not target_blk:
                raise HTTPException(status_code=404, detail=f"박스 id={req.box_id}를 찾을 수 없습니다.")
            backup_path = target_blk.get("ai_backup_path")
            crop_rect = target_blk.get("ai_crop_rect")

        if backup_path and crop_rect:
            restore_box_from_backup(cleaned_path, backup_path, crop_rect)

        with _STORE_LOCK:
            target_blk["ai_replaced"] = False
            updated_blocks = list(blocks)

        typesetter = MangaTypesetter(
            font_path=font_path if font_path else None,
            font_scale=font_scale,
            stroke_width=stroke_width,
            max_font_size=max_font_size,
            style_fonts=style_fonts,
        )
        typesetter.render(
            cleaned_image_path=cleaned_path,
            blocks=updated_blocks,
            output_path=final_path,
            save_output=True,
        )
        if zip_path and all_pages:
            _build_batch_zip(all_pages, Path(zip_path))

        return {
            "ok": True,
            "cleaned_data_uri": _encode_cleaned_data_uri(cleaned_path),
            "message": "원본 클린본 복구 완료!",
        }

    # Gradio 테마 자체의 다크모드 토큰(*_dark)도 모두 화이트/블랙 라이트 값으로 고정
    manga_theme = gr.themes.Monochrome().set(
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f4f4f5",
        background_fill_secondary_dark="#f4f4f5",
        block_background_fill="rgba(255, 255, 255, 0.94)",
        block_background_fill_dark="rgba(255, 255, 255, 0.94)",
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#ffffff",
        table_odd_background_fill="#f9f9fb",
        table_odd_background_fill_dark="#f9f9fb",
        body_text_color="#111111",
        body_text_color_dark="#111111",
        body_text_color_subdued="#444444",
        body_text_color_subdued_dark="#444444",
        block_label_text_color="#111111",
        block_label_text_color_dark="#111111",
        code_background_fill="#f0f0f0",
        code_background_fill_dark="#f0f0f0",
    )

    return gr.mount_gradio_app(
        api,
        demo,
        path="/",
        theme=manga_theme,
        css=MANGA_THEME_CSS,
        head=PARENT_BRIDGE_HEAD,
        allowed_paths=[
            str(DEFAULT_OUTPUTS_DIR),
            str(DEFAULT_SAMPLES_DIR),
            str(DEFAULT_FONTS_DIR),
            str(STATIC_DIR),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="일본어 만화 자동 역식 웹 앱 (FastAPI + Gradio)")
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
    demo.queue(default_concurrency_limit=2)

    if args.share:
        demo.launch(
            server_name=args.host,
            server_port=args.port,
            share=True,
            inbrowser=False,
            head=PARENT_BRIDGE_HEAD,
            allowed_paths=[
                str(DEFAULT_OUTPUTS_DIR),
                str(DEFAULT_SAMPLES_DIR),
                str(DEFAULT_FONTS_DIR),
                str(STATIC_DIR),
            ],
        )
        return

    fastapi_app = create_fastapi_app(demo)
    url = f"http://{args.host}:{args.port}"
    print(f"\n* Running FastAPI + Gradio on {url}")
    print(f"* Interactive Editor Save API: POST {url}/api/editor/save\n")

    if not args.no_browser and args.host in ("127.0.0.1", "localhost"):
        threading.Timer(1.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
