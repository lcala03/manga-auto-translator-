"""
만화 자동 역식 파이프라인 핵심 모듈 패키지.

1단계: ocr_module (텍스트 영역 탐지 + 읽기 순서 정렬 + 일본어 OCR)
2단계: inpaint_module (하이브리드 LaMa 글씨 지우기), translate_module (Gemini/Ollama 문맥 번역)
3단계: typeset_module (한국어 자동 줄바꿈·최적 크기 식자 렌더링)
"""

from .inpaint_module import (
    InpaintResult,
    MangaInpainter,
    run_inpaint_pipeline,
)
from .ocr_module import (
    ComicTextDetector,
    MangaOCRPipeline,
    OCRPipelineResult,
    TextBlock,
    run_ocr_pipeline,
    sort_manga_reading_order,
)
from .translate_module import (
    DEFAULT_ENGINE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MangaTranslator,
    TranslatedBlock,
    TranslationResult,
    run_translation_pipeline,
)
from .typeset_module import (
    DEFAULT_FONTS_DIR,
    MangaTypesetter,
    TypesetResult,
    find_default_korean_font,
    list_available_korean_fonts,
    run_typeset_pipeline,
)

__all__ = [
    # 1단계: OCR
    "ComicTextDetector",
    "MangaOCRPipeline",
    "OCRPipelineResult",
    "TextBlock",
    "run_ocr_pipeline",
    "sort_manga_reading_order",
    # 2단계: 인페인팅
    "InpaintResult",
    "MangaInpainter",
    "run_inpaint_pipeline",
    # 2단계: 문맥 번역
    "DEFAULT_ENGINE",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "MangaTranslator",
    "TranslatedBlock",
    "TranslationResult",
    "run_translation_pipeline",
    # 3단계: 한국어 식자
    "DEFAULT_FONTS_DIR",
    "MangaTypesetter",
    "TypesetResult",
    "find_default_korean_font",
    "list_available_korean_fonts",
    "run_typeset_pipeline",
]
