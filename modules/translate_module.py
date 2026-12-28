"""
2단계 핵심 모듈 (2/2): 문맥 기반 일본어 → 한국어 만화 번역 모듈 (Gemini / Ollama 전환형)

[핵심 설계 포인트]
1. 1단계(`outputs/ocr_result.json`)의 대사 리스트 전체를 번호(`id`)와 함께 JSON 배열로 묶어
   LLM에 한 번에 전달합니다. 이를 통해 한 페이지 내 앞뒤 문맥과 캐릭터 말투(반말/존댓말)가
   자연스럽게 이어지도록 번역합니다.
2. `engine="gemini"` 또는 `engine="ollama"` 인자(또는 `.env` 설정)만으로 번역 백엔드를
   손쉽게 전환할 수 있습니다.
   - Gemini 모드: 최신 `google-genai` SDK(`client.interactions.create`) + JSON Schema 강제 출력
   - Ollama 모드: 로컬 Ollama 서버(`http://localhost:11434/api/chat`) 호출
3. LLM 응답 파싱 실패, 마크다운 코드블록 혼입, 항목 누락 등에 대비한 방어적 파싱/검증 로직을 포함합니다.
4. 출력(`outputs/translated_result.json`)에는 `id`, `original`, `translated`뿐 아니라
   원본 `bbox` 좌표도 함께 보존하여 추후 3단계(한국어 식자)에 바로 연결할 수 있습니다.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import requests
from dotenv import load_dotenv
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_module import DATA_ROOT, DEFAULT_OUTPUTS_DIR, PROJECT_ROOT, OCRPipelineResult, TextBlock


# ==============================================================================
# 환경 변수(.env) 로드 및 기본 모델 설정 상수 (손쉽게 변경 가능)
# ==============================================================================
load_dotenv(DATA_ROOT / ".env")
if DATA_ROOT != PROJECT_ROOT and (PROJECT_ROOT / ".env").is_file():
    load_dotenv(PROJECT_ROOT / ".env", override=False)

TranslationEngine = Literal["gemini", "ollama"]

DEFAULT_ENGINE: TranslationEngine = os.getenv("TRANSLATE_ENGINE", "gemini").strip().lower()  # type: ignore[assignment]
DEFAULT_GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma4:12b")
DEFAULT_OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
DEFAULT_GLOSSARY_PATH: Path = DATA_ROOT / "glossary.txt"

# 일본어 히라가나(\u3040-\u309F), 가타카나(\u30A0-\u30FF), 한자(\u4E00-\u9FFF) 잔류 감지 정규식
_JP_KANJI_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_JP_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")

VALID_TEXT_STYLES = ("dialogue", "shout", "sfx_heavy", "sfx_soft", "title")


def normalize_text_style(raw_style: Any) -> str:
    """LLM이 반환한 스타일 태그를 5가지 표준 값 중 하나로 정규화합니다."""
    s = str(raw_style or "dialogue").strip().lower()
    if s in VALID_TEXT_STYLES:
        return s
    return "dialogue"


def has_japanese_or_kanji(text: str) -> bool:
    """문자열에 일본어(히라가나·가타카나) 또는 한자가 한 글자라도 남아 있는지 검사합니다."""
    return bool(_JP_KANJI_RE.search(text or ""))


_INVISIBLE_CTRL_RE = re.compile(r"[\r\t\u200b\u200c\u200d\ufeff\u2060\x00-\x08\x0b\x0c\x0e-\x1f]")
_DECOR_BULLET_RE = re.compile(r"[□■☐☑☒※▶▷◀◁●○◆◇▪▫★☆♥♡♪♫△▽▲▼◎◯]+")


def sanitize_translated_text(text: str) -> str:
    """
    번역문에서 폰트 깨짐(□)을 유발하는 제어문자·장식 특수기호·전각 기호를 정제합니다.
    """
    if not text:
        return ""
    s = _INVISIBLE_CTRL_RE.sub("", str(text)).replace("\u00a0", " ")
    replacements = {
        "…": "...",
        "‥": "..",
        "〜": "~",
        "～": "~",
        "・": " ",
        "•": " ",
        "「": '"',
        "」": '"',
        "『": "'",
        "』": "'",
        "！？": "!?",
        "？！": "?!",
        "⁉": "!?",
        "⁈": "?!",
        "‼": "!!",
        "―": "-",
        "—": "-",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    # 불필요한 박스/불릿/화살표 기호 제거
    s = _DECOR_BULLET_RE.sub("", s)
    # 줄 단위로 불필요한 연속 공백 정리
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def load_glossary_file(path: str | Path = DEFAULT_GLOSSARY_PATH) -> str:
    """저장된 `glossary.txt` 용어집/말투 메모를 불러옵니다 (없으면 빈 문자열 반환)."""
    p = Path(path)
    if p.is_file():
        try:
            return p.read_text(encoding="utf-8").strip()
        except Exception:
            return ""
    return ""


def save_glossary_file(content: str, path: str | Path = DEFAULT_GLOSSARY_PATH) -> str:
    """사용자가 입력한 용어집/말투 메모를 `glossary.txt`에 저장해 앱 재시작 후에도 유지합니다."""
    p = Path(path)
    p.write_text((content or "").strip(), encoding="utf-8")
    return str(p)


# ==============================================================================
# 만화 번역 전용 시스템 프롬프트
# ==============================================================================
MANGA_TRANSLATION_SYSTEM_PROMPT = """너는 일본 만화(망가)를 한국어로 자연스럽게 번역하는 베테랑 전문 역식자야.
사용자는 한 페이지에 등장하는 대사들을 일본 만화 읽기 순서(id: 1, 2, 3...)대로 묶은 JSON 배열을 전달할 거야.

[번역 규칙]
1. 반드시 페이지 전체의 대사 흐름을 먼저 파악한 뒤, 앞뒤 문맥과 캐릭터 간 관계에 맞게 말투(반말/존댓말, 감정선)를 일관되게 유지해.
2. 직역투나 번역기 말투를 피하고, 실제 한국 정발 만화처럼 간결하고 생동감 있는 구어체 한국어로 자연스럽게 의역해.
3. 의성어, 의태어, 감탄사(예: っ, あっ, くそっ, ドキッ 등)도 한국 만화 표현으로 자연스럽게 살려줘.
4. OCR 인식 오타가 문맥상 명백히 보이는 경우(예: 비슷한 한자/가나 오인식), 문맥에 맞게 자연스럽게 보정해서 번역해.
5. 말풍선 크기를 고려해 번역문이 지나치게 길어지지 않도록 간결하게 다듬어.
6. 만화 페이지 이미지가 함께 제공된 경우, 캐릭터의 표정·성별·상황·말풍선 모양(외침/속삭임/당황 등)을 직접 눈으로 확인하고 그 분위기에 딱 맞는 말투로 의역해.
7. 사용자가 [고유명사 및 말투 용어집]을 제공한 경우, 그 표기와 말투 규칙을 최우선으로 철저히 지켜.
8. [절대 규칙] 절대 히라가나, 가타카나, 한자를 한 글자도 남기지 말고, 의성어·감탄사·부사(예: そろそろ, やっぱり, ちょっと 등)까지 빠짐없이 자연스러운 100% 한국어(한글)로 번역해.
9. 각 대사의 분위기와 성격에 맞는 `style` 태그를 아래 5가지 중 하나로 반드시 분류해 줘:
   - `"dialogue"`: 일반 말풍선 대사, 독백
   - `"shout"`: 소리치는 대사, 외침, 강한 놀람/강조(느낌표가 강하거나 뾰족한 말풍선)
   - `"sfx_heavy"`: 강한 효과음·타격음 (예: 쾅, 우르릉, 퍽, 번쩍)
   - `"sfx_soft"`: 가벼운 효과음·손글씨·말풍선 밖 짧은 멘트 (예: 두근, 사락, 쓱, 끄덕)
   - `"title"`: 만화 제목, 화 타이틀, 소제목, 네모 나레이션/해설 박스
10. [특수기호 금지] 장식용 특수기호(□, ■, ※, ▶, ◀, ●, ○, ◆, ★, ・, 이모지 등)는 절대 출력하지 말고, 순수 한글·영어·숫자와 기본 문장부호(. , ? ! ~ - ...)만 사용해.

[출력 형식 규칙 - 매우 중요]
- 반드시 입력받은 항목의 id 개수와 정확히 동일한 개수의 JSON 배열만 출력해.
- 각 원소는 {"id": 정수, "original": "입력 원문", "translated": "한국어 번역문", "style": "dialogue|shout|sfx_heavy|sfx_soft|title"} 형태여야 해.
- JSON 문자열 내부에는 큰따옴표(")를 절대 직접 쓰지 말고 작은따옴표(')를 사용해.
- 설명, 인사말, 주석, 마크다운 코드블록(```json 등)은 절대 추가하지 말고 순수 JSON만 출력해.
"""

# ==============================================================================
# 로컬 Ollama (12B급) 전용 경량 시스템 프롬프트 — 단순 {"1": "번역문"} 딕셔너리 포맷
# ==============================================================================
OLLAMA_TRANSLATION_SYSTEM_PROMPT = """너는 일본 만화 대사를 자연스러운 한국어 구어체로 번역하는 전문 만화 역식자야.

[번역 규칙]
1. 전체 대사의 앞뒤 문맥과 캐릭터 말투(반말/존댓말)를 자연스럽게 이어서 번역해.
2. 딱딱한 직역이나 번역기 말투를 피하고, 한국 정발 만화처럼 간결하고 생동감 있게 의역해.
3. 일본어 히라가나·가타카나·한자를 단 한 글자도 남기지 말고, 의성어·감탄사까지 100% 한국어(한글)로 번역해.
4. 장식용 특수기호(□, ■, ※, ▶, ●, ★ 등)는 쓰지 말고 한글·영문·숫자와 기본 문장부호(. , ? ! ~ - ...)만 사용해.

[출력 형식 - 매우 중요]
- 반드시 입력 번호를 문자열 키로 하는 단순 JSON 객체 하나만 출력해.
  예시: {"1": "안녕!", "2": "배고프지 않아?"}
- 설명, 인사말, 코드블록 없이 순수 JSON 객체만 출력해.
"""


# ==============================================================================
# 데이터 구조 정의
# ==============================================================================
@dataclass
class TranslatedBlock:
    """번역이 완료된 단일 말풍선 블록 정보 (3단계 식자 모듈 입력 표준)."""

    id: int
    original: str
    translated: str
    bbox: Optional[List[int]] = None
    typeset_box: Optional[List[int]] = None
    label: str = "text_bubble"
    style: str = "dialogue"
    margin_type: Optional[str] = None
    confidence: Optional[float] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["confidence"] is not None:
            data["confidence"] = round(float(data["confidence"]), 4)
        return data


@dataclass
class TranslationResult:
    """페이지 단위 번역 전체 결과."""

    engine: str
    model: str
    image_path: Optional[str]
    blocks: List[TranslatedBlock]
    output_json_path: Optional[str] = None

    def to_json_dict(self) -> dict:
        return {
            "engine": self.engine,
            "model": self.model,
            "image_path": self.image_path,
            "num_blocks": len(self.blocks),
            # 요구사항 형식 [{"id": 1, "original": "...", "translated": "..."}]에
            # 3단계 식자용 bbox/confidence를 함께 보관합니다.
            "translations": [b.to_dict() for b in self.blocks],
        }


# ==============================================================================
# JSON 스키마 생성 및 방어적 파싱 유틸리티
# ==============================================================================
def _build_translation_json_schema(expected_count: int) -> Dict[str, Any]:
    """Gemini / Ollama 구조화 출력용 JSON Schema를 생성합니다."""
    return {
        "type": "array",
        "minItems": expected_count,
        "maxItems": expected_count,
        "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "original": {"type": "string"},
                "translated": {"type": "string"},
                "style": {
                    "type": "string",
                    "enum": ["dialogue", "shout", "sfx_heavy", "sfx_soft", "title"],
                },
            },
            "required": ["id", "original", "translated", "style"],
        },
    }


_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)


def _strip_think_tags(text: str) -> str:
    """추론 모델 응답에 섞인 `<think>...</think>` 블록을 제거합니다."""
    return _THINK_TAG_RE.sub("", text or "").strip()


def _extract_json_payload(raw_text: str) -> Any:
    """
    LLM 응답 문자열에서 순수 JSON 객체/배열을 안전하게 추출합니다.
    `<think>...</think>` 블록, 마크다운 코드블록(```json ... ```), 앞뒤 부가 텍스트가 섞여 있어도 복구합니다.
    """
    cleaned = _strip_think_tags(raw_text)

    # 1차 시도: 그대로 파싱
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2차 시도: ```json ... ``` 코드블록 내부 추출
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3차 시도: 첫 '[' ~ 마지막 ']' 구간 추출 (JSON 배열)
    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
        try:
            return json.loads(cleaned[arr_start : arr_end + 1])
        except json.JSONDecodeError:
            pass

    # 4차 시도: 첫 '{' ~ 마지막 '}' 구간 추출 (JSON 객체)
    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        try:
            return json.loads(cleaned[obj_start : obj_end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"LLM 응답에서 유효한 JSON을 파싱할 수 없습니다.\n원본 응답:\n{raw_text[:500]}")


def _normalize_parsed_list(parsed: Any) -> List[Dict[str, Any]]:
    """
    파싱된 JSON이 리스트가 아니라 {"translations": [...]} 같은 딕셔너리 래퍼 형태인 경우에도
    내부 배열을 안전하게 꺼내 반환합니다.
    """
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]

    if isinstance(parsed, dict):
        for key in ("translations", "items", "results", "blocks", "data"):
            val = parsed.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
        # 단일 객체가 온 경우 리스트로 감쌈
        if "id" in parsed and "translated" in parsed:
            return [parsed]

    raise ValueError(f"예상한 JSON 배열 형식이 아닙니다: {type(parsed).__name__}")


def _encode_image_for_vision(image_path: str | Path, max_side: int = 1024, quality: int = 75) -> Optional[str]:
    """만화 이미지를 비전(Vision) LLM 전송용 경량 JPEG(base64)로 변환합니다."""
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            scale = min(1.0, max_side / max(1, max(w, h)))
            if scale < 1.0:
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


# ==============================================================================
# 번역기 클래스 (Gemini / Ollama 전환형)
# ==============================================================================
class MangaTranslator:
    """
    Gemini API(`google-genai`)와 로컬 Ollama API를 자유롭게 전환할 수 있는
    페이지 문맥 기반 일본어 → 한국어 만화 번역기.
    """

    def __init__(
        self,
        engine: TranslationEngine = DEFAULT_ENGINE,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        gemini_api_key: Optional[str] = None,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: int = 60,
        glossary: Optional[str] = None,
        use_vision: bool = False,
    ) -> None:
        """
        Args:
            engine: 번역 엔진 선택 ("gemini" 또는 "ollama")
            gemini_model: Gemini 모델명 (기본값: "gemini-3.5-flash-lite")
            gemini_api_key: Gemini API 키 (None이면 `.env`의 `GEMINI_API_KEY` 사용)
            ollama_model: Ollama 로컬 모델명 (기본값: "qwen2.5:14b")
            ollama_url: Ollama 채팅 API 엔드포인트 (기본값: "http://localhost:11434/api/chat")
            timeout_seconds: API 요청 타임아웃(초)
            glossary: 캐릭터 이름·호칭·말투 용어집 텍스트 (선택)
            use_vision: True이면 만화 페이지 이미지를 함께 전송해 표정·상황 기반 비전 문맥 번역 수행 (Gemini 모드)
        """
        normalized_engine = engine.strip().lower()
        if normalized_engine not in ("gemini", "ollama"):
            raise ValueError(f"지원하지 않는 번역 엔진입니다: '{engine}' ('gemini' 또는 'ollama'를 사용하세요)")

        self.engine: TranslationEngine = normalized_engine  # type: ignore[assignment]
        self.gemini_model = gemini_model
        raw_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if raw_key and any(
            tok in raw_key.lower()
            for tok in ("your_gemini_api_key", "your_api_key", "api_key_here", "placeholder", "여기에", "발급받은")
        ):
            raw_key = ""
        self.gemini_api_key = raw_key or None
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.timeout_seconds = timeout_seconds
        self.glossary = (glossary or "").strip()
        self.use_vision = bool(use_vision)

        self._gemini_client = None

    @property
    def active_model_name(self) -> str:
        """현재 선택된 엔진의 모델명을 반환합니다."""
        return self.gemini_model if self.engine == "gemini" else self.ollama_model

    def _get_gemini_client(self):
        """`google-genai` SDK 클라이언트를 지연 초기화합니다."""
        if self._gemini_client is None:
            if not self.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY가 설정되어 있지 않습니다.\n"
                    f"프로젝트 루트의 `.env` 파일에 `GEMINI_API_KEY=발급받은키`를 입력하거나 "
                    "`.env.example`을 복사해 `.env`를 생성해 주세요."
                )
            try:
                from google import genai
            except ImportError as exc:
                raise ImportError(
                    "google-genai 패키지가 설치되어 있지 않습니다.\n"
                    "`pip install -U google-genai` 명령어로 설치해 주세요."
                ) from exc

            self._gemini_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options={"timeout": int(self.timeout_seconds * 1000)},
            )
        return self._gemini_client

    def _build_system_prompt(self) -> str:
        """용어집/말투 메모가 있으면 시스템 프롬프트 최상단에 고정 규칙으로 자동 삽입합니다."""
        if not self.glossary:
            return MANGA_TRANSLATION_SYSTEM_PROMPT
        return (
            "[고정 용어집 및 말투 규칙 - 반드시 준수할 것]\n"
            f"{self.glossary}\n\n"
            "==================================================\n\n"
            f"{MANGA_TRANSLATION_SYSTEM_PROMPT}"
        )

    @staticmethod
    def _format_previous_context(
        previous_context: Optional[Sequence[str]],
        max_lines: int = 8,
    ) -> str:
        """
        다중 페이지 일괄 번역 시 직전 페이지의 번역된 대사 마지막 5~10줄(기본 8줄)을
        참고용 문맥 블록으로 포맷합니다. 이전 대사가 출력에 중복되지 않도록 강한 제약을 포함합니다.
        """
        if not previous_context:
            return ""
        cleaned_lines = [
            re.sub(r"\s+", " ", str(line)).strip()
            for line in previous_context
            if str(line or "").strip()
        ]
        if not cleaned_lines:
            return ""
        tail = cleaned_lines[-max(5, min(10, int(max_lines))):]
        bullet_block = "\n".join(f"- {ln}" for ln in tail)
        return (
            "[이전 페이지 문맥 (참고용 — 절대 출력에 포함하지 말 것)]\n"
            f"{bullet_block}\n\n"
            "[중요 제약]\n"
            "- 위 [이전 페이지 문맥]은 직전 페이지의 한국어 대화 흐름과 캐릭터 말투(반말/존댓말) 일관성을 유지하기 위한 참고 자료야.\n"
            "- 위 이전 페이지 대사를 번역 결과 JSON에 절대 중복 출력하거나 포함하지 말고, "
            "오직 아래 [이번에 번역할 대사 목록]의 항목들만 정확히 같은 id와 개수로 번역해 출력해.\n\n"
        )

    def _build_user_prompt(
        self,
        payload_items: List[Dict[str, Any]],
        previous_context: Optional[Sequence[str]] = None,
    ) -> str:
        """페이지 전체 대사 JSON 배열을 담은 사용자 프롬프트를 생성합니다."""
        input_json = json.dumps(payload_items, ensure_ascii=False, indent=2)
        ctx_prefix = self._format_previous_context(previous_context)
        return (
            f"{ctx_prefix}"
            f"[이번에 번역할 대사 목록 (총 {len(payload_items)}개)]\n"
            f"아래는 일본 만화 페이지의 대사 목록(총 {len(payload_items)}개)이야.\n"
            "전체 문맥과 캐릭터 말투를 자연스럽게 연결해서 한국어 만화 구어체로 번역하고, "
            f"반드시 정확히 {len(payload_items)}개 항목을 가진 JSON 배열로만 응답해 줘.\n\n"
            f"{input_json}"
        )

    def _call_gemini(
        self,
        user_prompt: str,
        expected_count: int,
        vision_image_paths: Optional[Sequence[str | Path]] = None,
    ) -> str:
        """최신 `google-genai` SDK의 Interactions API로 고속 JSON 번역 결과를 요청합니다."""
        client = self._get_gemini_client()
        system_prompt = self._build_system_prompt()

        # 비전 모드가 켜져 있고 이미지가 제공되면 만화 페이지를 함께 첨부 (멀티모달 문맥 번역)
        input_payload: Any = user_prompt
        if self.use_vision and vision_image_paths:
            parts: List[Dict[str, Any]] = []
            for img_p in vision_image_paths[:3]:
                b64 = _encode_image_for_vision(img_p)
                if b64:
                    parts.append({"type": "image", "mime_type": "image/jpeg", "data": b64})
            if parts:
                parts.append({"type": "text", "text": user_prompt})
                input_payload = parts

        # minItems/maxItems 스키마 제약은 서버 측 문법 컴파일로 수십 초 지연될 수 있어
        # mime_type="application/json" + thinking_level="minimal"로 고속 응답을 확보합니다.
        interaction = client.interactions.create(
            model=self.gemini_model,
            system_instruction=system_prompt,
            input=input_payload,
            generation_config={"thinking_level": "minimal"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
            },
            store=False,
        )

        if not interaction.output_text:
            raise RuntimeError("Gemini API로부터 비어 있는 응답을 받았습니다.")
        return interaction.output_text

    def _build_ollama_system_prompt(self) -> str:
        """로컬 Ollama 전용 경량 시스템 프롬프트 (용어집이 있으면 최상단에 추가)."""
        if not self.glossary:
            return OLLAMA_TRANSLATION_SYSTEM_PROMPT
        return (
            "[고정 용어집 및 말투 규칙 - 반드시 준수]\n"
            f"{self.glossary}\n\n"
            f"{OLLAMA_TRANSLATION_SYSTEM_PROMPT}"
        )

    def _build_ollama_user_prompt(
        self,
        source_blocks: List[Dict[str, Any]],
        previous_context: Optional[Sequence[str]] = None,
    ) -> str:
        """로컬 모델이 가장 잘 파싱하는 단순 {"1": "원문", "2": "원문"} JSON 객체 프롬프트를 생성합니다."""
        input_dict = {str(blk["id"]): str(blk["text"]).strip() for blk in source_blocks}
        input_json = json.dumps(input_dict, ensure_ascii=False, indent=2)
        ctx_prefix = self._format_previous_context(previous_context)
        return (
            f"{ctx_prefix}"
            f"[이번에 번역할 대사 목록 (총 {len(input_dict)}개)]\n"
            f"아래 {len(input_dict)}개의 일본어 만화 대사를 자연스러운 한국어 구어체로 번역해 줘.\n"
            "반드시 같은 번호 키를 가진 단순 JSON 객체({\"1\": \"번역문\", \"2\": \"번역문\"})로만 답해.\n\n"
            f"{input_json}"
        )

    def _post_ollama_chat(self, request_body: Dict[str, Any], timeout_sec: int = 60) -> Dict[str, Any]:
        """Ollama `/api/chat` 호출 공통 래퍼 (`think` 필드 400 거부 시 키 제거 후 1회 자동 재요청)."""
        try:
            response = requests.post(
                self.ollama_url,
                json=request_body,
                timeout=timeout_sec,
            )
            if response.status_code == 400 and "think" in request_body:
                print(
                    f"[Ollama] model={self.ollama_model} 'think' 필드 미지원(HTTP 400) → 키 제거 후 재요청",
                    flush=True,
                )
                fallback_body = {k: v for k, v in request_body.items() if k != "think"}
                response = requests.post(
                    self.ollama_url,
                    json=fallback_body,
                    timeout=timeout_sec,
                )
            response.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise ConnectionError(
                f"로컬 Ollama 서버({self.ollama_url})에 연결할 수 없습니다.\n"
                "Ollama가 실행 중인지 확인하고, 모델이 설치되어 있는지 확인해 주세요 "
                f"(예: `ollama run {self.ollama_model}`)."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Ollama API 호출 실패 (HTTP {response.status_code}): {response.text}"
            ) from exc
        return response.json()

    def _call_ollama(self, user_prompt: str, expected_count: int) -> str:
        """
        로컬 Ollama 서버(`/api/chat`)에 경량 단순 JSON 딕셔너리 번역을 요청합니다.
        - `think: False` + `keep_alive: "10m"` + `num_ctx: 4096` + `temperature: 0.38`
        - `format: "json"` + `timeout=60` + Raw 300자 및 소요시간 로그 출력
        """
        system_prompt = self._build_ollama_system_prompt()
        request_body: Dict[str, Any] = {
            "model": self.ollama_model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": "10m",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "num_ctx": 4096,
                "num_predict": 2048,
                "temperature": 0.38,
            },
        }

        t0 = time.perf_counter()
        data = self._post_ollama_chat(request_body, timeout_sec=60)
        elapsed = time.perf_counter() - t0

        raw_content = data.get("message", {}).get("content", "") or data.get("response", "")
        content = _strip_think_tags(raw_content)
        print(
            f"[Ollama] model={self.ollama_model} | blocks={expected_count}개 | 소요시간={elapsed:.1f}s",
            flush=True,
        )
        print(f"[Ollama Raw 300자] {content[:300]}", flush=True)
        if not content:
            raise RuntimeError(f"Ollama 응답에 번역 내용이 비어 있습니다: {data}")
        return content

    def _call_ollama_single_line(self, original_text: str) -> str:
        """
        미번역/일본어 잔존 항목 1건만 `"format": "json"` 없이 순수 텍스트 1줄로 즉시 재번역합니다.
        """
        prompt = f"다음 일본어 만화 대사만 자연스러운 한국어로 번역해 줘(설명 금지): {original_text}"
        messages: List[Dict[str, str]] = []
        if self.glossary:
            messages.append(
                {
                    "role": "system",
                    "content": f"[용어집/말투]\n{self.glossary}\n설명 없이 한국어 번역 대사 1줄만 출력해.",
                }
            )
        messages.append({"role": "user", "content": prompt})

        request_body: Dict[str, Any] = {
            "model": self.ollama_model,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "messages": messages,
            "options": {
                "num_ctx": 2048,
                "num_predict": 256,
                "temperature": 0.38,
            },
        }
        data = self._post_ollama_chat(request_body, timeout_sec=30)
        raw = data.get("message", {}).get("content", "") or data.get("response", "")
        cleaned = _strip_think_tags(raw).strip().strip('"').strip("'").strip()
        # 혹시 여러 줄 설명이 붙었으면 첫 의미 있는 줄 사용
        first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
        return sanitize_translated_text(first_line)

    def _parse_ollama_and_retry(
        self,
        raw_response: str,
        source_blocks: List[Dict[str, Any]],
    ) -> List[TranslatedBlock]:
        """
        Ollama 단순 딕셔너리 JSON(`{"1": "번역문", ...}`)을 파싱하고,
        히라가나·카타카나가 남아 있거나 원문과 동일하거나 비어 있는 미번역 항목만
        1줄 평문 재번역(최대 1회)으로 자동 복구합니다.
        """
        by_id: Dict[int, str] = {}
        try:
            parsed = _extract_json_payload(raw_response)
            if isinstance(parsed, dict):
                # {"1": "번역문"} 또는 {"translations": {...}} 대응
                target_dict = parsed
                for wrapper_key in ("translations", "result", "results", "data"):
                    if isinstance(parsed.get(wrapper_key), dict):
                        target_dict = parsed[wrapper_key]
                        break
                for k, v in target_dict.items():
                    try:
                        kid = int(str(k).strip())
                        if isinstance(v, dict) and "translated" in v:
                            by_id[kid] = str(v["translated"]).strip()
                        elif isinstance(v, str):
                            by_id[kid] = v.strip()
                    except (ValueError, TypeError):
                        continue
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and "id" in item and "translated" in item:
                        try:
                            by_id[int(item["id"])] = str(item["translated"]).strip()
                        except (ValueError, TypeError):
                            continue
        except Exception:
            # 정규식 폴백: "1": "번역문" 형태 개별 복구
            for m in re.finditer(r'"(\d+)"\s*:\s*"((?:\\.|[^"\\])*)"', raw_response):
                try:
                    by_id[int(m.group(1))] = m.group(2).replace('\\"', '"').replace("\\n", "\n").strip()
                except Exception:
                    continue

        def _is_untranslated(tr_text: str, orig_text: str) -> bool:
            if not tr_text or not tr_text.strip():
                return True
            if _JP_KANA_RE.search(tr_text):
                return True
            if tr_text.strip() == orig_text.strip() and has_japanese_or_kanji(orig_text):
                return True
            return False

        results: List[TranslatedBlock] = []
        untranslated_indices: List[int] = []

        for src in source_blocks:
            block_id = int(src["id"])
            original_text = str(src.get("text", src.get("original", ""))).strip()
            raw_tr = by_id.get(block_id, "")
            cleaned_tr = sanitize_translated_text(raw_tr) if raw_tr else ""

            if _is_untranslated(cleaned_tr, original_text):
                untranslated_indices.append(len(results))
                final_tr = cleaned_tr if cleaned_tr else original_text
            else:
                final_tr = cleaned_tr

            results.append(
                TranslatedBlock(
                    id=block_id,
                    original=original_text,
                    translated=final_tr,
                    bbox=src.get("bbox"),
                    typeset_box=src.get("typeset_box") or src.get("bbox"),
                    label=str(src.get("label", "text_bubble")),
                    style=str(src.get("style", "dialogue")),
                    margin_type=src.get("margin_type"),
                    confidence=src.get("confidence"),
                )
            )

        total_n = len(results)
        retry_k = len(untranslated_indices)
        ok_m = total_n - retry_k
        print(
            f"[Ollama] 전체 {total_n}개 | 1차 성공 {ok_m}개 | 미번역 재시도 {retry_k}개",
            flush=True,
        )

        # 미번역 항목만 format="json" 끄고 1줄씩 최대 1회 즉시 재번역
        for r_idx in untranslated_indices:
            blk = results[r_idx]
            try:
                retried = self._call_ollama_single_line(blk.original)
                if retried and not _is_untranslated(retried, blk.original):
                    print(
                        f"[Ollama 1줄 재번역 성공] id={blk.id}: '{blk.original}' -> '{retried}'",
                        flush=True,
                    )
                    blk.translated = retried
                elif retried:
                    blk.translated = retried
            except Exception as exc:
                print(f"[Ollama 1줄 재번역 실패] id={blk.id}: {exc}", flush=True)

        return results

    def _parse_and_validate(
        self,
        raw_response: str,
        source_blocks: List[Dict[str, Any]],
        raise_on_parse_error: bool = False,
    ) -> List[TranslatedBlock]:
        """
        LLM 응답 JSON을 파싱하고, 입력 `source_blocks`의 `id`와 1:1 매칭하여 검증합니다.
        JSON 문법이 미세하게 깨졌을 때도 정규식으로 항목별 복구를 시도합니다.
        """
        by_id: Dict[int, str] = {}
        style_by_id: Dict[int, str] = {}
        parse_error: Optional[Exception] = None
        try:
            parsed = _extract_json_payload(raw_response)
            items = _normalize_parsed_list(parsed)
            for item in items:
                if "id" in item and "translated" in item:
                    try:
                        item_id = int(item["id"])
                        by_id[item_id] = str(item["translated"]).strip()
                        if "style" in item:
                            style_by_id[item_id] = normalize_text_style(item["style"])
                    except (ValueError, TypeError):
                        continue
        except Exception as exc:
            parse_error = exc
            # 2차 복구: 문자열 내부 따옴표 등으로 전체 JSON 파싱이 깨진 경우 개별 항목 정규식 추출
            pattern = re.compile(
                r'"id"\s*:\s*(\d+)[\s\S]*?"translated"\s*:\s*"((?:\\.|[^"\\])*)"',
                flags=re.MULTILINE,
            )
            for m in pattern.finditer(raw_response):
                try:
                    by_id[int(m.group(1))] = m.group(2).replace('\\"', '"').replace("\\n", "\n").strip()
                except Exception:
                    continue

        if parse_error is not None and not by_id:
            if raise_on_parse_error:
                raise ValueError(f"LLM 응답 JSON 파싱 실패: {parse_error}") from parse_error
            print(f"[경고] LLM 응답 JSON 파싱 중 오류가 발생했습니다: {parse_error}")
            print("       원문을 임시 번역값으로 채워 안전하게 반환합니다.")

        results: List[TranslatedBlock] = []
        missing_ids: List[int] = []

        for src in source_blocks:
            block_id = int(src["id"])
            original_text = str(src.get("text", src.get("original", ""))).strip()
            translated_text = by_id.get(block_id)

            if translated_text is None:
                missing_ids.append(block_id)
                translated_text = original_text  # 누락 시 안전 폴백
            else:
                translated_text = sanitize_translated_text(translated_text)

            results.append(
                TranslatedBlock(
                    id=block_id,
                    original=original_text,
                    translated=translated_text,
                    bbox=src.get("bbox"),
                    typeset_box=src.get("typeset_box") or src.get("bbox"),
                    label=str(src.get("label", "text_bubble")),
                    style=style_by_id.get(block_id, "dialogue"),
                    margin_type=src.get("margin_type"),
                    confidence=src.get("confidence"),
                )
            )

        if missing_ids:
            print(f"[경고] 일부 블록(id={missing_ids})의 번역이 응답에서 누락되어 원문으로 대체했습니다.")

        return results

    def _retry_japanese_leftovers(
        self,
        translated_blocks: List[TranslatedBlock],
        max_retries: int = 2,
    ) -> List[TranslatedBlock]:
        """
        번역 결과에 일본어(히라가나·가타카나)나 한자가 남아 있는 항목만 골라
        최대 `max_retries`회 자동 재번역하여 100% 한국어(한글)로 덮어씁니다.
        """
        for attempt in range(1, max_retries + 1):
            dirty_blocks = [b for b in translated_blocks if has_japanese_or_kanji(b.translated)]
            if not dirty_blocks:
                break

            retry_items = [
                {
                    "id": b.id,
                    "original": b.original,
                    "previous_translation": b.translated,
                }
                for b in dirty_blocks
            ]
            retry_json = json.dumps(retry_items, ensure_ascii=False, indent=2)
            retry_prompt = (
                "아래 번역 항목들에 일본어(히라가나·가타카나)와 한자가 그대로 남아있다. "
                "한국어 전용 폰트에서 □로 깨지므로, 원문의 의미를 살려 히라가나·가타카나·한자를 "
                "단 한 글자도 남기지 말고 100% 한국어(한글)로만 다시 번역하라.\n"
                "의성어·감탄사·부사(예: そろそろ 등)도 반드시 자연스러운 한글로 바꿔라.\n"
                f"반드시 입력과 동일한 id를 가진 정확히 {len(retry_items)}개 항목의 JSON 배열"
                "([{\"id\": 정수, \"original\": \"원문\", \"translated\": \"100% 한국어 번역문\"}])로만 응답해 줘.\n\n"
                f"{retry_json}"
            )

            print(
                f"[RETRY] 일본어/한자 잔류 감지 ({len(dirty_blocks)}개, 시도 {attempt}/{max_retries}) "
                f"→ 재번역 요청 중..."
            )

            try:
                if self.engine == "gemini":
                    raw_retry = self._call_gemini(
                        retry_prompt,
                        expected_count=len(retry_items),
                        vision_image_paths=None,
                    )
                else:
                    raw_retry = self._call_ollama(retry_prompt, expected_count=len(retry_items))

                by_id: Dict[int, str] = {}
                try:
                    parsed = _extract_json_payload(raw_retry)
                    items = _normalize_parsed_list(parsed)
                    for item in items:
                        if "id" in item and "translated" in item:
                            try:
                                by_id[int(item["id"])] = str(item["translated"]).strip()
                            except (ValueError, TypeError):
                                continue
                except Exception:
                    pattern = re.compile(
                        r'"id"\s*:\s*(\d+)[\s\S]*?"translated"\s*:\s*"((?:\\.|[^"\\])*)"',
                        flags=re.MULTILINE,
                    )
                    for m in pattern.finditer(raw_retry):
                        try:
                            by_id[int(m.group(1))] = m.group(2).replace('\\"', '"').replace("\\n", "\n").strip()
                        except Exception:
                            continue

                for blk in dirty_blocks:
                    new_text = by_id.get(blk.id)
                    if new_text:
                        before = blk.translated
                        blk.translated = sanitize_translated_text(new_text)
                        print(f"[RETRY] 일본어 잔류 감지 → 재번역 완료: [id={blk.id}] '{before}' -> '{blk.translated}'")
            except Exception as exc:
                print(f"[RETRY] 재번역 시도 {attempt}/{max_retries} 실패 (기존 결과 유지): {exc}")
                break

        return translated_blocks

    def translate_blocks(
        self,
        blocks: Sequence[TextBlock | Dict[str, Any]],
        image_path: Optional[str] = None,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
        raise_on_parse_error: bool = False,
        vision_image_paths: Optional[Sequence[str | Path]] = None,
        previous_context: Optional[Sequence[str]] = None,
    ) -> TranslationResult:
        """
        한 페이지의 텍스트 블록 리스트를 문맥 기반으로 일괄 번역합니다.

        Args:
            blocks: 1단계 OCR 결과의 블록 리스트 (`TextBlock` 또는 dict)
            image_path: 원본 이미지 경로 (메타데이터 보존용)
            output_path: 결과 JSON 저장 경로 (None이면 `outputs/translated_result.json`)
            save_output: 디스크에 JSON 저장 여부

        Returns:
            TranslationResult
        """
        normalized_blocks: List[Dict[str, Any]] = []
        for idx, blk in enumerate(blocks, start=1):
            if isinstance(blk, TextBlock):
                normalized_blocks.append(
                    {
                        "id": blk.id,
                        "text": blk.text,
                        "bbox": blk.bbox,
                        "typeset_box": blk.typeset_box,
                        "label": blk.label,
                        "margin_type": blk.margin_type,
                        "confidence": blk.confidence,
                    }
                )
            else:
                normalized_blocks.append(
                    {
                        "id": int(blk.get("id", idx)),
                        "text": str(blk.get("text", blk.get("original", ""))),
                        "bbox": blk.get("bbox"),
                        "typeset_box": blk.get("typeset_box") or blk.get("bbox"),
                        "label": str(blk.get("label", "text_bubble")),
                        "margin_type": blk.get("margin_type"),
                        "confidence": blk.get("confidence"),
                    }
                )

        if not normalized_blocks:
            translated_blocks: List[TranslatedBlock] = []
        else:
            prev_ctx_count = len([x for x in (previous_context or []) if str(x or "").strip()])
            ctx_tag = f", prev_context={min(8, prev_ctx_count)}줄" if prev_ctx_count else ""
            if self.engine == "gemini":
                payload_items = [
                    {"id": blk["id"], "original": blk["text"]}
                    for blk in normalized_blocks
                ]
                user_prompt = self._build_user_prompt(payload_items, previous_context=previous_context)
                print(
                    f"[MangaTranslator] 번역 요청 중... "
                    f"(engine={self.engine}, model={self.active_model_name}, blocks={len(payload_items)}개{ctx_tag})",
                    flush=True,
                )
                v_paths = list(vision_image_paths) if vision_image_paths else ([image_path] if image_path else None)
                raw_response = self._call_gemini(
                    user_prompt,
                    expected_count=len(payload_items),
                    vision_image_paths=v_paths,
                )
                translated_blocks = self._parse_and_validate(
                    raw_response,
                    normalized_blocks,
                    raise_on_parse_error=raise_on_parse_error,
                )
                # 일본어(히라가나·가타카나)·한자 잔류 항목 자동 감지 및 최대 2회 재번역
                translated_blocks = self._retry_japanese_leftovers(translated_blocks, max_retries=2)
            else:
                ollama_prompt = self._build_ollama_user_prompt(normalized_blocks, previous_context=previous_context)
                print(
                    f"[MangaTranslator] 번역 요청 중... "
                    f"(engine=ollama, model={self.active_model_name}, blocks={len(normalized_blocks)}개{ctx_tag})",
                    flush=True,
                )
                raw_response = self._call_ollama(ollama_prompt, expected_count=len(normalized_blocks))
                translated_blocks = self._parse_ollama_and_retry(raw_response, normalized_blocks)

        saved_path: Optional[str] = None
        result = TranslationResult(
            engine=self.engine,
            model=self.active_model_name,
            image_path=image_path,
            blocks=translated_blocks,
        )

        if save_output:
            target_path = Path(output_path) if output_path else (DEFAULT_OUTPUTS_DIR / "translated_result.json")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path = str(target_path)
            result.output_json_path = saved_path
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(result.to_json_dict(), f, ensure_ascii=False, indent=2)

        return result

    def translate_from_ocr_result(
        self,
        ocr_result: OCRPipelineResult,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TranslationResult:
        """1단계 `OCRPipelineResult` 객체를 그대로 받아 번역하는 편의 메서드."""
        return self.translate_blocks(
            blocks=ocr_result.blocks,
            image_path=ocr_result.image_path,
            output_path=output_path,
            save_output=save_output,
        )

    def translate_from_json(
        self,
        ocr_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "ocr_result.json",
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
    ) -> TranslationResult:
        """1단계가 저장한 `outputs/ocr_result.json` 파일을 읽어 일괄 번역합니다."""
        json_path = Path(ocr_json_path)
        if not json_path.exists():
            raise FileNotFoundError(
                f"1단계 OCR 결과 파일이 없습니다: {json_path}\n"
                "먼저 `python modules/ocr_module.py`를 실행해 주세요."
            )

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return self.translate_blocks(
            blocks=data.get("blocks", []),
            image_path=data.get("image_path"),
            output_path=output_path,
            save_output=save_output,
        )


# ==============================================================================
# 간편 호출 함수
# ==============================================================================
def run_translation_pipeline(
    ocr_json_path: str | Path = DEFAULT_OUTPUTS_DIR / "ocr_result.json",
    output_path: str | Path = DEFAULT_OUTPUTS_DIR / "translated_result.json",
    engine: TranslationEngine = DEFAULT_ENGINE,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
) -> TranslationResult:
    """`outputs/ocr_result.json`을 읽어 문맥 번역을 수행하고 `outputs/translated_result.json`에 저장합니다."""
    translator = MangaTranslator(
        engine=engine,
        gemini_model=gemini_model,
        ollama_model=ollama_model,
    )
    return translator.translate_from_json(ocr_json_path=ocr_json_path, output_path=output_path)


# ==============================================================================
# 단독 실행 테스트용 CLI (`python modules/translate_module.py`)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="2단계(2/2): 문맥 기반 일본어 → 한국어 만화 번역 테스트 (Gemini / Ollama)"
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
        default=str(DEFAULT_OUTPUTS_DIR / "translated_result.json"),
        help="번역 결과 JSON 저장 경로 (기본값: outputs/translated_result.json)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["gemini", "ollama"],
        default=DEFAULT_ENGINE,
        help="번역 엔진 선택 (gemini 또는 ollama)",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini 모델명 (기본값: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Ollama 모델명 (기본값: {DEFAULT_OLLAMA_MODEL})",
    )
    args = parser.parse_args()

    translator = MangaTranslator(
        engine=args.engine,
        gemini_model=args.gemini_model,
        ollama_model=args.ollama_model,
    )
    result = translator.translate_from_json(
        ocr_json_path=args.ocr_json,
        output_path=args.output,
    )

    print("\n================ [번역 결과] ================")
    print(f"  - 사용 엔진/모델: {result.engine} / {result.model}")
    print(f"  - 저장 경로     : {result.output_json_path}")
    for block in result.blocks:
        print(f"  [{block.id:02d}] {block.original}  ==>  {block.translated}")


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from modules.translate_module import main as _pkg_main
        _pkg_main()
    else:
        main()
