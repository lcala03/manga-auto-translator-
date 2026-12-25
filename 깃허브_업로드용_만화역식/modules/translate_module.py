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
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import requests
from dotenv import load_dotenv

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_module import DEFAULT_OUTPUTS_DIR, PROJECT_ROOT, OCRPipelineResult, TextBlock


# ==============================================================================
# 환경 변수(.env) 로드 및 기본 모델 설정 상수 (손쉽게 변경 가능)
# ==============================================================================
load_dotenv(PROJECT_ROOT / ".env")

TranslationEngine = Literal["gemini", "ollama"]

DEFAULT_ENGINE: TranslationEngine = os.getenv("TRANSLATE_ENGINE", "gemini").strip().lower()  # type: ignore[assignment]
DEFAULT_GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
DEFAULT_OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")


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

[출력 형식 규칙 - 매우 중요]
- 반드시 입력받은 항목의 id 개수와 정확히 동일한 개수의 JSON 배열만 출력해.
- 각 원소는 {"id": 정수, "original": "입력 원문", "translated": "한국어 번역문"} 형태여야 해.
- JSON 문자열 내부에는 큰따옴표(")를 절대 직접 쓰지 말고 작은따옴표(')를 사용해.
- 설명, 인사말, 주석, 마크다운 코드블록(```json 등)은 절대 추가하지 말고 순수 JSON만 출력해.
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
            },
            "required": ["id", "original", "translated"],
        },
    }


def _extract_json_payload(raw_text: str) -> Any:
    """
    LLM 응답 문자열에서 순수 JSON 객체/배열을 안전하게 추출합니다.
    마크다운 코드블록(```json ... ```)이나 앞뒤 부가 텍스트가 섞여 있어도 복구합니다.
    """
    cleaned = raw_text.strip()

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
    ) -> None:
        """
        Args:
            engine: 번역 엔진 선택 ("gemini" 또는 "ollama")
            gemini_model: Gemini 모델명 (기본값: "gemini-helium")
            gemini_api_key: Gemini API 키 (None이면 `.env`의 `GEMINI_API_KEY` 사용)
            ollama_model: Ollama 로컬 모델명 (기본값: "qwen2.5:14b")
            ollama_url: Ollama 채팅 API 엔드포인트 (기본값: "http://localhost:11434/api/chat")
            timeout_seconds: API 요청 타임아웃(초)
        """
        normalized_engine = engine.strip().lower()
        if normalized_engine not in ("gemini", "ollama"):
            raise ValueError(f"지원하지 않는 번역 엔진입니다: '{engine}' ('gemini' 또는 'ollama'를 사용하세요)")

        self.engine: TranslationEngine = normalized_engine  # type: ignore[assignment]
        self.gemini_model = gemini_model
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.timeout_seconds = timeout_seconds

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

    def _build_user_prompt(self, payload_items: List[Dict[str, Any]]) -> str:
        """페이지 전체 대사 JSON 배열을 담은 사용자 프롬프트를 생성합니다."""
        input_json = json.dumps(payload_items, ensure_ascii=False, indent=2)
        return (
            f"아래는 일본 만화 한 페이지의 대사 목록(총 {len(payload_items)}개)이야.\n"
            "전체 문맥과 말투를 자연스럽게 연결해서 한국어 만화 구어체로 번역하고, "
            f"반드시 정확히 {len(payload_items)}개 항목을 가진 JSON 배열로만 응답해 줘.\n\n"
            f"{input_json}"
        )

    def _call_gemini(self, user_prompt: str, expected_count: int) -> str:
        """최신 `google-genai` SDK의 Interactions API로 고속 JSON 번역 결과를 요청합니다."""
        client = self._get_gemini_client()

        # minItems/maxItems 스키마 제약은 서버 측 문법 컴파일로 수십 초 지연될 수 있어
        # mime_type="application/json" + thinking_level="minimal"로 2~5초대 고속 응답을 확보합니다.
        interaction = client.interactions.create(
            model=self.gemini_model,
            system_instruction=MANGA_TRANSLATION_SYSTEM_PROMPT,
            input=user_prompt,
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

    def _call_ollama(self, user_prompt: str, expected_count: int) -> str:
        """로컬 Ollama 서버(`/api/chat`)에 문맥 번역을 요청합니다."""
        schema = _build_translation_json_schema(expected_count)
        request_body = {
            "model": self.ollama_model,
            "stream": False,
            # Ollama 0.5+는 format에 JSON Schema를 직접 전달할 수 있어 출력 형식을 강력히 보장합니다.
            "format": schema,
            "messages": [
                {"role": "system", "content": MANGA_TRANSLATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.3,
            },
        }

        try:
            response = requests.post(
                self.ollama_url,
                json=request_body,
                timeout=self.timeout_seconds,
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

        data = response.json()
        content = data.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError(f"Ollama 응답에 번역 내용이 비어 있습니다: {data}")
        return content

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
        parse_error: Optional[Exception] = None
        try:
            parsed = _extract_json_payload(raw_response)
            items = _normalize_parsed_list(parsed)
            for item in items:
                if "id" in item and "translated" in item:
                    try:
                        item_id = int(item["id"])
                        by_id[item_id] = str(item["translated"]).strip()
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

            results.append(
                TranslatedBlock(
                    id=block_id,
                    original=original_text,
                    translated=translated_text,
                    bbox=src.get("bbox"),
                    confidence=src.get("confidence"),
                )
            )

        if missing_ids:
            print(f"[경고] 일부 블록(id={missing_ids})의 번역이 응답에서 누락되어 원문으로 대체했습니다.")

        return results

    def translate_blocks(
        self,
        blocks: Sequence[TextBlock | Dict[str, Any]],
        image_path: Optional[str] = None,
        output_path: Optional[str | Path] = None,
        save_output: bool = True,
        raise_on_parse_error: bool = False,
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
                        "confidence": blk.confidence,
                    }
                )
            else:
                normalized_blocks.append(
                    {
                        "id": int(blk.get("id", idx)),
                        "text": str(blk.get("text", blk.get("original", ""))),
                        "bbox": blk.get("bbox"),
                        "confidence": blk.get("confidence"),
                    }
                )

        if not normalized_blocks:
            translated_blocks: List[TranslatedBlock] = []
        else:
            # LLM에 보낼 입력은 깔끔하게 id와 original 원문만 묶어 토큰을 절약
            payload_items = [
                {"id": blk["id"], "original": blk["text"]}
                for blk in normalized_blocks
            ]
            user_prompt = self._build_user_prompt(payload_items)

            print(
                f"[MangaTranslator] 번역 요청 중... "
                f"(engine={self.engine}, model={self.active_model_name}, blocks={len(payload_items)}개)"
            )

            if self.engine == "gemini":
                raw_response = self._call_gemini(user_prompt, expected_count=len(payload_items))
            else:
                raw_response = self._call_ollama(user_prompt, expected_count=len(payload_items))

            translated_blocks = self._parse_and_validate(
                raw_response,
                normalized_blocks,
                raise_on_parse_error=raise_on_parse_error,
            )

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
