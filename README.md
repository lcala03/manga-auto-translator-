# 일본어 만화 자동 역식 웹 앱 (Manga Auto Translator)

일본어 만화(망가) 이미지를 올리면 **말풍선 탐지 → 일본어 OCR → 원본 글씨 지우기(인페인팅) → 문맥 기반 한국어 번역 → 한국어 식자**까지 한 번에 자동으로 처리해 주는 로컬 웹 앱입니다.

- **여러 장 일괄 역식(Batch)** 후 한 번에 `ZIP` 파일로 다운로드할 수 있습니다.
- **단일 이미지 정밀 편집**에서 번역이 어색한 말풍선만 표에서 직접 고쳐 **0.1초 만에 다시 식자**할 수 있습니다.
- **NVIDIA GPU(CUDA)** 가속을 지원하며, GPU가 없어도 CPU 모드로 동작합니다.

---

## 1. 빠른 설치 방법 (초보자 가이드)

> **사전 준비:** [Python 3.10 ~ 3.12](https://www.python.org/downloads/) 설치 시 반드시 **`Add python.exe to PATH`** 체크박스를 체크해 주세요.

### ① 코드 다운로드
- **Git이 없는 경우 (가장 쉬움):** 이 페이지 상단 초록색 **`<> Code`** 버튼 → **`Download ZIP`** 클릭 후 원하는 폴더에 압축을 풉니다.
- **Git이 있는 경우:**
  ```bash
  git clone https://github.com/lcala03/manga-auto-translator-.git
  cd manga-auto-translator-
  ```

### ② 패키지 설치 (Windows PowerShell 기준)
압축을 푼 폴더에서 PowerShell을 열고 아래 명령어를 순서대로 복사해 실행하세요.

```powershell
# 1. 가상환경 생성 및 활성화
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. PyTorch 설치
# [NVIDIA 그래픽카드(RTX 등)가 있는 경우 - 권장]
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# [NVIDIA 그래픽카드가 없는 경우 (CPU 전용)]
# pip install torch torchvision

# 3. 필수 패키지 설치
pip install -r requirements.txt

# 4. (Python 3.12 환경 호환성 보정)
pip install --upgrade "pillow>=11.0.0" "numpy>=2.0.2"
```

<details>
<summary>macOS / Linux 설치 명령어 보기</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
pip install --upgrade "pillow>=11.0.0" "numpy>=2.0.2"
# Linux에서 한국어 기본 폰트가 없을 경우:
# sudo apt-get install -y fonts-nanum
```
</details>

---

## 2. 실행 방법

- **Windows:** 폴더 안의 **`run_app.bat`** 파일을 **더블클릭**하세요.
- **터미널 직접 실행:**
  ```bash
  python app.py
  ```
잠시 후 브라우저에서 **`http://127.0.0.1:7860`** 화면이 자동으로 열립니다.  
*(최초 1회 실행 시 텍스트 탐지 모델·OCR 모델·LaMa 인페인팅 모델 가중치가 자동으로 다운로드됩니다.)*

### 여러 사람이 함께 쓰도록 공유하기 (선택)
```bash
# 같은 와이파이/내부 네트워크(LAN)의 다른 PC·스마트폰에서 접속 허용
python app.py --host 0.0.0.0 --port 7860

# 외부 지인과 임시 공개 링크(*.gradio.live)로 바로 공유
python app.py --share
```

---

## 3. 웹 화면 사용법

### STEP 1. 번역 엔진 준비 (둘 중 하나 선택)

#### 방법 A: Gemini API 사용 (가장 빠르고 추천)
1. [Google AI Studio API Key 발급 페이지](https://aistudio.google.com/apikey)에서 본인 API 키를 발급받습니다.
2. 웹 화면 상단의 **`본인 Gemini API Key`** 입력칸에 붙여넣습니다.
   - 입력한 키는 서버에 저장되지 않으며 본인 세션의 번역에만 사용됩니다.
   - *(매번 붙여넣기 귀찮다면 `.env.example`을 `.env`로 복사해 `GEMINI_API_KEY=발급받은키`를 저장해 두면 자동 적용됩니다.)*
3. 기본 모델은 빠른 일괄 처리에 최적화된 `gemini-3.5-flash-lite`입니다.

#### 방법 B: 로컬 Ollama 사용 (완전 무료 · 오프라인)
1. [Ollama](https://ollama.com/)를 설치하고 터미널에서 `ollama pull qwen2.5:14b`를 실행합니다.
2. 웹 화면 상단에서 **`로컬 Ollama`**를 선택하면 API 키 없이 무료로 번역할 수 있습니다.

---

### STEP 2. 만화 번역 & 식자 실행

#### 탭 1: 여러 장 일괄 역식 (Batch) — 한 화 통째로 번역할 때
1. 일본어 만화 이미지 여러 장을 드래그해서 올립니다 (파일명 순서대로 자동 정렬됩니다).
2. **`선택한 이미지 전체 일괄 역식 실행`** 버튼을 누릅니다.
3. `[1/3 OCR·지우기] → [2/3 문맥 묶음 번역] → [3/3 한국어 식자]`가 자동으로 진행됩니다.
4. 완료되면 오른쪽 갤러리에서 결과를 확인하고 **`batch_translated.zip`** 파일로 한 번에 다운로드합니다.

#### 탭 2: 단일 이미지 역식 & 대사 수정 — 1장씩 꼼꼼하게 다듬을 때
1. 이미지를 1장 올리고 **`전체 자동 역식 실행`**을 누릅니다.
2. 오른쪽 탭에서 **최종 역식본 / 클린본(글씨 지운 버전) / 디버그 박스 / 텍스트 마스크**를 비교할 수 있습니다.
3. 번역이 마음에 안 드는 말풍선이 있다면, 하단 표의 **`한국어 번역문`** 칸을 더블클릭해 수정한 뒤 **`수정된 대사로 다시 식자하기`**를 누르면 0.1초 만에 새 이미지로 반영됩니다.

---

## 4. 커스텀 한국어 폰트 적용하기

- 프로젝트의 `fonts/` 폴더에 원하는 만화용 한국어 폰트(`.ttf`, `.otf`)를 넣고 앱을 다시 켜면, 웹 화면의 **`한국어 폰트 선택`** 목록에 자동으로 추가됩니다.
- 별도 폰트를 넣지 않아도 Windows(`맑은 고딕 Bold`, `나눔고딕`), macOS, Linux 기본 한국어 폰트를 자동 탐색합니다.

---

## 5. 자주 묻는 질문 (FAQ)

- **Q. 모델 파일을 따로 다운로드해야 하나요?**
  - 아니요. 처음 실행하면 `comic-text-detector`, `manga-ocr`, `LaMa` 모델이 자동으로 다운로드됩니다.
- **Q. NVIDIA 그래픽카드가 없어도 실행되나요?**
  - 네, CPU 모드로도 정상 동작합니다. 다만 NVIDIA GPU(CUDA)가 있으면 OCR과 인페인팅 속도가 훨씬 빠릅니다.
- **Q. 웹 화면에 입력한 내 Gemini API 키가 다른 사람에게 보이나요?**
  - 아니요. 브라우저 세션별로 격리되어 동작하며, 입력한 키는 서버 파일에 저장되지 않습니다.

---

## 폴더 구조

```text
manga-auto-translator/
├── app.py                   # 다중 사용자 지원 Gradio 웹 앱 (단일 + 여러 장 일괄)
├── run_app.bat              # Windows 원클릭 실행 파일
├── test_phase2.py           # CLI 통합 테스트 스크립트
├── modules/
│   ├── ocr_module.py        # 1단계: 텍스트 영역 탐지 + 읽기 순서 정렬 + 일본어 OCR
│   ├── inpaint_module.py    # 2단계: 하이브리드 LaMa 글씨 지우기
│   ├── translate_module.py  # 2단계: Gemini / Ollama 문맥 기반 번역
│   └── typeset_module.py    # 3단계: 한국어 자동 줄바꿈·최적 크기 식자
├── models/                  # 모델 가중치 자동 저장 폴더
├── fonts/                   # 커스텀 한국어 폰트(.ttf, .otf) 추가 폴더
├── samples/                 # 테스트용 샘플 이미지 (test.png)
├── outputs/                 # 세션별 결과물 저장 폴더
├── .env.example             # 환경 변수 설정 예시
└── requirements.txt
```
