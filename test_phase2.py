"""
1단계(OCR) → 2단계(하이브리드 LaMa 인페인팅) → 2단계(문맥 번역) 통합 테스트 스크립트

[사용 예시]
  # 1) Gemini로 전체 파이프라인 실행 (.env에 GEMINI_API_KEY 필요)
  python test_phase2.py --image samples/test.png --engine gemini

  # 2) 로컬 Ollama(qwen2.5:14b)로 전체 파이프라인 실행
  python test_phase2.py --image samples/test.png --engine ollama --ollama-model qwen2.5:14b

  # 3) 이미 생성된 outputs/ocr_result.json을 재사용하고 인페인팅만 빠르게 확인
  python test_phase2.py --skip-ocr --skip-translate
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modules.inpaint_module import MangaInpainter
from modules.ocr_module import DEFAULT_OUTPUTS_DIR, DEFAULT_SAMPLES_DIR, MangaOCRPipeline
from modules.translate_module import (
    DEFAULT_ENGINE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    MangaTranslator,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1단계(OCR) → 2단계(인페인팅 + 문맥 번역) 통합 테스트 스크립트"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=str(DEFAULT_SAMPLES_DIR / "test.png"),
        help="입력 만화 이미지 경로 (기본값: samples/test.png)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR),
        help="결과 파일 저장 폴더 (기본값: outputs/)",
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
    parser.add_argument(
        "--force-lama",
        action="store_true",
        help="단색 말풍선 고속 채우기를 끄고 모든 텍스트 영역을 LaMa로 강제 인페인팅",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="1단계 OCR을 건너뛰고 기존 outputs/ocr_result.json을 사용",
    )
    parser.add_argument(
        "--skip-translate",
        action="store_true",
        help="번역 단계를 건너뛰고 인페인팅(cleaned.png)까지만 테스트",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_json_path = out_dir / "ocr_result.json"
    cleaned_path = out_dir / "cleaned.png"
    translated_json_path = out_dir / "translated_result.json"

    # ==========================================================================
    # Step 1: 텍스트 영역 탐지 + 일본어 OCR
    # ==========================================================================
    ocr_result = None
    if args.skip_ocr:
        print(f"[Step 1] OCR 건너뜀 → 기존 결과 사용: {ocr_json_path}")
    else:
        print(f"\n[Step 1] 텍스트 탐지 및 일본어 OCR 실행: {args.image}")
        ocr_pipeline = MangaOCRPipeline()
        ocr_result = ocr_pipeline.process_image(image_path=args.image, output_dir=out_dir)
        print(f"  -> 탐지된 텍스트 블록: {len(ocr_result.blocks)}개")

    # ==========================================================================
    # Step 2-1: 하이브리드 글씨 지우기 (단색 고속 채우기 + LaMa 인페인팅)
    # ==========================================================================
    print("\n[Step 2-1] 하이브리드 인페인팅 실행 중...")
    inpainter = MangaInpainter(force_lama=args.force_lama)
    if ocr_result is not None:
        inpaint_result = inpainter.inpaint_from_ocr_result(
            ocr_result=ocr_result,
            output_path=cleaned_path,
        )
    else:
        inpaint_result = inpainter.inpaint_from_json(
            ocr_json_path=ocr_json_path,
            output_path=cleaned_path,
        )

    print(f"  -> 클린본 저장 완료   : {inpaint_result.cleaned_path}")
    print(f"  -> 단색 고속 채우기   : {inpaint_result.solid_filled_ids}")
    print(f"  -> LaMa 정교 인페인팅 : {inpaint_result.lama_inpainted_ids} (LaMa 실행={inpaint_result.used_lama})")

    # ==========================================================================
    # Step 2-2: 문맥 기반 일본어 → 한국어 일괄 번역 (Gemini / Ollama)
    # ==========================================================================
    if args.skip_translate:
        print("\n[Step 2-2] 번역 단계 건너뜀 (--skip-translate)")
        return

    print(f"\n[Step 2-2] 문맥 기반 한국어 번역 실행 중... (engine={args.engine})")
    translator = MangaTranslator(
        engine=args.engine,
        gemini_model=args.gemini_model,
        ollama_model=args.ollama_model,
    )
    if ocr_result is not None:
        trans_result = translator.translate_from_ocr_result(
            ocr_result=ocr_result,
            output_path=translated_json_path,
        )
    else:
        trans_result = translator.translate_from_json(
            ocr_json_path=ocr_json_path,
            output_path=translated_json_path,
        )

    print(f"  -> 번역 JSON 저장 완료: {trans_result.output_json_path}")
    for blk in trans_result.blocks:
        print(f"  [{blk.id:02d}] {blk.original}  ==>  {blk.translated}")


if __name__ == "__main__":
    main()
