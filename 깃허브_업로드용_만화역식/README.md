# 일본어 만화 자동 역식 웹 앱 (Manga Auto Translator)

일본어 만화 이미지를 올리면 **말풍선 탐지 → 일본어 OCR → 원본 글씨 지우기(인페인팅) → 문맥 기반 한국어 번역 → 한국어 식자**까지 한 번에 자동 처리해 주는 다중 사용자 지원 Gradio 웹 앱입니다.

## 주요 기능

- **1단계 — 텍스트 영역 탐지 & 일본어 OCR (`modules/ocr_module.py`)**
  - `comic-text-detector` (ONNX)로 텍스트 영역(`bbox`)과 픽셀 단위 텍스트 마스크를 동시에 추출합니다.
  - 일본 만화 읽기 순서(**오른쪽 위 → 왼쪽 아래**)로 자동 정렬한 뒤 `manga-ocr`로 세로쓰기/가로쓰기 일본어 원문을 인식합니다.
- **2단계 — 하이브리드 글씨 지우기 & 문맥 기반 번역 (`modules/inpaint_module.py`, `modules/translate_module.py`)**
  - **하이브리드 인페인팅**: 흰색 등 단색 말풍선은 주변 중앙값 색상으로 즉시 채우고, 스크린톤·배경 그림 위 텍스트만 `LaMa`(`simple-lama-inpainting`, CUDA 가속)로 정교하게 복원합니다. (말풍선 바깥의 제목 로고나 그림은 손대지 않고 보존합니다.)
  - **Gemini / Ollama 전환형 번역**: 한 페이지(또는 여러 페이지 묶음)의 대사를 문맥째로 묶어 번역해 말투(반말/존댓말)를 자연스럽게 유지합니다.
- **3단계 — 한국어 식자 & 다중 사용자 웹 스튜디오 (`modules/typeset_module.py`, `app.py`)**
  - 자동 줄바꿈, 박스 크기에 맞춘 최적 폰트 크기 계산, 중앙 정렬, 배경 밝기별 글자색·외곽선 자동 적용.
  - **단일 이미지 정밀 편집**: 표에서 번역문을 직접 수정한 뒤 0.1초 만에 재식자 가능.
  - **여러 장 일괄 역식(Batch)**: 여러 페이지를 한 번에 올려 묶음 번역 후 갤러리 미리보기 + `ZIP` 일괄 다운로드.
  - **다중 사용자 안전 설계**: 세션별 작업 폴더 격리(`outputs/sessions/<id>/`), 사용자별 API 키 입력(BYOK, 서버 미저장), GPU 큐(`demo.queue`) 지원.

---

## 폴더 구조

```text
manga-translator/
├── app.py                   # 다중 사용자 지원 Gradio 웹 앱 (단일 + 여러 장 일괄)
├── run_app.bat              # Windows 원클릭 실행 스크립트
├── test_phase2.py           # CLI 통합 테스트 스크립트
├── modules/
│   ├── __init__.py
│   ├── ocr_module.py        # 1단계: 텍스트 탐지 + 읽기 순서 정렬 + manga-ocr
│   ├── inpaint_module.py    # 2단계: 하이브리드 LaMa 글씨 지우기
│   ├── translate_module.py  # 2단계: Gemini / Ollama 문맥 번역
│   └── typeset_module.py    # 3단계: 한국어 자동 식자 렌더링
├── models/                  # 모델 가중치 (최초 실행 시 자동 다운로드)
├── fonts/                   # 사용자 커스텀 한국어 폰트(.ttf, .otf) 추가 폴더
├── samples/                 # 테스트용 샘플 이미지 (test.png 포함)
├── outputs/                 # 세션별 실행 결과물 (git 제외)
├── .env.example             # 환경 변수 설정 예시
└── requirements.txt
```

---

## 설치 방법

Python 3.10 ~ 3.12 환경을 권장합니다.

```bash
# 1. 저장소 클론 및 이동
git clone <your-repo-url>
cd manga-translator

# 2. 가상환경 생성 및 활성화
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. PyTorch 설치 (NVIDIA GPU 사용 시 CUDA 버전 먼저 설치)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. 필수 패키지 설치
pip install -r requirements.txt
```

> **참고**: `simple-lama-inpainting` 설치 후 Python 3.12 환경에서 `pillow`/`numpy` 버전 충돌이 발생할 경우 아래 명령어로 최신 버전을 유지해 주세요:
> ```bash
> pip install --upgrade "pillow>=11.0.0" "numpy>=2.0.2"
> ```

---

## 실행 방법

### 1) 로컬 실행 (기본)
```bash
python app.py
```
또는 Windows에서 `run_app.bat`을 더블클릭하면 자동으로 브라우저(`http://127.0.0.1:7860`)가 열립니다.

### 2) 여러 사람이 함께 쓰도록 공유 실행
```bash
# 같은 와이파이/내부 네트워크(LAN)의 다른 PC·모바일에서 접속 허용
python app.py --host 0.0.0.0 --port 7860

# 외부 친구들과 임시 공개 링크(*.gradio.live)로 바로 공유
python app.py --share
```

---

## 번역 엔진 설정 (Gemini / Ollama)

1. **브라우저에서 각자 API 키 입력 (권장 — 다중 사용자용)**
   - 웹 앱 상단 **Gemini API Key** 칸에 본인의 [Google AI Studio API 키](https://aistudio.google.com/apikey)를 입력해 사용합니다.
   - 입력한 키는 서버에 저장되지 않으며 본인 세션의 번역 요청에만 사용됩니다.
2. **개인 로컬/단독 서버에서 `.env`로 자동 로드**
   - `.env.example`을 `.env`로 복사한 뒤 `GEMINI_API_KEY`를 입력하면 앱 실행 시 자동으로 불러옵니다.
3. **로컬 Ollama (완전 무료 오프라인 번역)**
   - [Ollama](https://ollama.com/) 설치 후 `ollama pull qwen2.5:14b`를 실행하고, 웹 UI에서 **로컬 Ollama**를 선택하면 API 키 없이 번역할 수 있습니다.

---

## 커스텀 한국어 폰트 추가

- 원하는 만화용 한국어 폰트(`.ttf`, `.otf`)를 `fonts/` 폴더에 넣으면 앱의 **한국어 폰트 선택** 드롭다운에 자동으로 표시됩니다.
- Linux 환경에서 시스템 한국어 폰트가 없다면 `sudo apt-get install fonts-nanum`으로 나눔 폰트를 설치하거나 `fonts/` 폴더에 폰트 파일을 넣어주세요.
