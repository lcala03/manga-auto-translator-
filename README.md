# NAZUNA

> **N**eural **A**uto **Z**one **U**nderstanding & **N**arrative **A**dapter  
> 일본어 만화 자동 역식 스튜디오 (v4.0.0)

**NAZUNA**는 일본어 만화 이미지(단일 페이지 · 다중 페이지 · `.zip` 압축 파일)를 넣으면 **말풍선/텍스트 탐지 → 원문 지우기(하이브리드 LaMa) → 문맥 기반 한국어 번역 → 스타일별 만화 폰트 식자 → 마우스 인터랙티브 편집**까지 한 번에 처리하는 전용 Windows 데스크톱 앱입니다.

---

## v4.0.0 주요 업데이트

- **웹 브라우저 없이 Windows 전용 데스크톱 앱 창으로 실행 (`desktop_app.py`, `run_app.bat`)**
  - 크롬/엣지 등 웹 브라우저 탭으로 들어가지 않고, 주소창 없는 **Windows 독립 프로그램 창(`pywebview`)** 안에서 바로 NAZUNA를 실행합니다.
  - 앱 창을 닫으면 백그라운드 로컬 서버도 자동으로 깔끔하게 종료됩니다.
- **NAZUNA 전용 앱 아이콘 적용 (`static/nazuna_icon.ico`, `static/nazuna_icon.png`)**
  - 바탕화면 바로가기, Windows 앱 창 타이틀바, 작업 표시줄, 파비콘에 나즈나 전용 아이콘이 모두 적용되었습니다.
- **중복 대사 차단 2중 안전장치**
  - 번역 직후 근접 동일/유사 대사 자동 삭제(`deduplicate_translated_blocks`) + 식자 직전 정면 충돌(40%↑) 중복 스킵 및 정상 대사 미세 충돌 해소 로직으로 말풍선 중복 겹침을 원천 차단합니다.

---

## 주요 기능 (v4.0.0)

### 1. AI 말풍선·대사 정밀 탐지 (`RT-DETR-v2` + `manga-ocr`)
- Hugging Face **`ogkalu/comic-text-and-bubble-detector`** (RT-DETR-v2, PyTorch CUDA)로 `bubble` / `text_bubble` / `text_free`를 정확히 분리 탐지합니다.
- **독백·나레이션 스마트 포함 모드**: 말풍선 밖 텍스트(`text_free`) 중 손글씨 효과음은 걸러내고 한자 포함 또는 6글자 이상 속마음/나레이션만 자동 포함합니다.
- **4방향(상·하·좌·우) 외곽 여백 문구 자동 분리**: 화 타이틀, 하단 예고, 좌·우측 캐릭터 소개·기둥 문구를 자동 감지해 이미지 바깥에 새 흰색 여백 띠를 안전하게 추가하고, 전체 말풍선 좌표를 자동 동기화합니다.
- **좌·우측 한국어 세로쓰기(위→아래, 오른쪽→왼쪽 열)**: `Pretendard-SemiBold` 폰트와 눈이 편한 먹색(`#222222`), 가로형 기호 90도 회전으로 깔끔하게 배치합니다. (단행본 모드 선택 시 외곽 여백 문구만 아예 제거 가능)

### 2. 하이브리드 원문 지우기 (`SimpleLama` CUDA)
- 단색 말풍선 내부는 초고속 중앙값 채우기로, 스크린톤·그림 위 대사는 GPU 가속 **LaMa 인페인팅**으로 깔끔하게 지웁니다.

### 3. 문맥 기반 한국어 번역 (`Gemini` / 로컬 `Ollama`)
- 페이지 전체 대사를 읽기 순서대로 묶어 번역해 캐릭터 말투와 문맥을 유지합니다.
- **비전(Vision) 문맥 번역** 지원 (표정·상황·말풍선 모양 반영) 및 **`glossary.txt` 용어집/말투 메모** 자동 저장.
- **일본어·한자 잔류 자동 감지 & 재번역 (최대 2회)**: 번역문에 히라가나·가타카나·한자가 남으면 자동으로 100% 한글로 재번역합니다.
- **분위기 스타일 5종 자동 분류**: `dialogue`(일반 대사), `shout`(외침), `sfx_heavy`(강한 효과음), `sfx_soft`(가벼운 효과음), `title`(제목/나레이션).

### 4. 스타일별 만화 전용 폰트 · 원본 글자 색상 · 기울기 식자
- 최초 실행 시 무료 상업용 한국어 만화 폰트를 `fonts/`에 자동 다운로드합니다:
  - 일반 대사: `NanumSquareRoundB.ttf`
  - 외침/강조: `BlackHanSans-Regular.ttf`
  - 강한 효과음: `NanumBrushScript-Regular.ttf`
  - 가벼운 효과음: `NanumPenScript-Regular.ttf`
  - 제목/나레이션: `DoHyeon-Regular.ttf` / `GowunBatang-Bold.ttf`
  - 외곽 여백/세로쓰기: `Pretendard-SemiBold.otf`
- 눈누 등에서 받은 커스텀 폰트를 `fonts/` 폴더에 넣으면 파일명 키워드로 자동 우선 매핑됩니다.
- **원본 글자 색상 자동 유지**: 컬러 만화/컬러 페이지의 빨강·파랑·분홍·흰색 글씨와 외곽선 색을 원본 픽셀에서 자동 추출해 그대로 식자합니다.
- **기울기 자동 추출**: 효과음·제목의 원본 기울기(`-45° ~ +45°`)를 `cv2.minAreaRect`로 추출해 회전 합성합니다.
- **2-Pass 페이지 내 폰트 크기 균일화** & 어절 단위 줄바꿈(문장부호 분리 방지).

### 5. 마우스 인터랙티브 편집기 & 제목·큰 효과음 AI 이미지 교체
- **FastAPI 직접 저장 (`POST /api/editor/save`)** 기반 마우스 편집기에서 드래그 이동, 8방향 크기 조절, 마우스 휠 1px 폰트 조절, 더블클릭 대사 수정, 글자색 컬러 피커, 스타일/개별 폰트/회전 각도 조절, **[가로/세로 전환]**을 실시간으로 편집할 수 있습니다.
- **`[AI로 자연스럽게 교체]` / `[원본 복구]`**: 복잡한 배경 위 제목이나 큰 효과음을 Gemini 이미지 편집 모델로 붓질감·배경 그대로 한국어로 교체(10px 알파 페더링 합성)하고, 1클릭으로 원복할 수 있습니다.
- **원클릭 프리셋 4종**: `[흑백 만화 기본]`, `[컬러 만화/표지]`, `[작은 대사 정밀 탐지]`, `[단행본 깔끔 모드]`.

---

## 설치 및 실행 방법 (Windows + NVIDIA GPU 기준)

### 가장 쉬운 방법: `run_app.bat` 원클릭 자동 설치 & 실행 (추천)
1. [Python 3.10 ~ 3.12](https://www.python.org/downloads/)가 설치되어 있는지 확인하세요. *(설치 시 `Add Python to PATH` 체크 필수)*
2. 압축을 푼 폴더에서 **`run_app.bat`을 더블클릭**하세요.
   - 최초 1회 실행 시 `.venv` 가상환경 생성 → PyTorch(CUDA) → 필수 패키지 설치까지 자동으로 진행됩니다. (약 3~5분 소요, 두 번째 실행부터는 바로 켜집니다.)
3. 웹 브라우저 없이 **NAZUNA 전용 Windows 앱 창**이 바로 열리면, 화면 상단에 본인의 [Google AI Studio Gemini API 키](https://aistudio.google.com/apikey)를 입력하거나 로컬 [Ollama](https://ollama.com/)를 선택해 바로 사용하세요. *(앱 창을 닫으면 서버도 자동 종료됩니다.)*

---

### 수동 설치 방법 (직접 터미널에서 설치하고 싶은 경우)
#### 1. Python 3.10 ~ 3.12 가상환경 생성
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. PyTorch (CUDA) 및 필수 패키지 설치
```powershell
# 1) NVIDIA GPU용 PyTorch 먼저 설치 (CUDA 12.4 기준)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) 필수 패키지 설치
pip install -r requirements.txt

# 3) Python 3.12 환경에서 Pillow/NumPy 호환성 유지
pip install --upgrade "Pillow>=11.0.0" "numpy>=2.0.2"
```

### 3. API 키 설정 (선택 — 앱 화면에서도 입력 가능)
`.env.example`을 `.env`로 복사한 뒤 [Google AI Studio](https://aistudio.google.com/apikey)에서 발급받은 Gemini API 키를 넣거나, 로컬 [Ollama](https://ollama.com/)를 사용하세요.

### 4. 데스크톱 앱 실행
```powershell
python desktop_app.py
```
또는 `run_app.bat`을 더블클릭하면 웹 브라우저 없이 **NAZUNA 전용 Windows 앱 창**으로 바로 실행됩니다. *(웹 브라우저로 열고 싶을 때만 `python app.py` 실행)*

---

## 보안 안내
- 본 저장소에는 개인 API 키(`.env`)나 용어집(`glossary.txt`)이 포함되어 있지 않습니다.
- 앱 UI에서 입력한 API 키는 서버 디스크에 저장되지 않습니다.
