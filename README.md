# NAZUNA

> **N**eural **A**uto **Z**one **U**nderstanding & **N**arrative **A**dapter  
> 일본어 만화 자동 역식 스튜디오 (v4.0.0)

**NAZUNA**는 일본어 만화 이미지(단일 페이지 · 다중 페이지 · `.zip` 압축 파일)를 넣으면 **말풍선/텍스트 탐지 → 원문 지우기(하이브리드 LaMa) → 문맥 기반 한국어 번역 → 스타일별 만화 폰트 식자 → 마우스 인터랙티브 편집 및 수동 보정**까지 한 번에 처리하는 전용 Windows 데스크톱 앱입니다.

---

## v4.0.0 주요 업데이트

- **웹 브라우저 없이 Windows 전용 데스크톱 앱 창으로 실행 (`desktop_app.py`, `run_app.bat`)**
  - 크롬/엣지 등 웹 브라우저 탭으로 들어가지 않고, 주소창 없는 **Windows 독립 프로그램 창(`pywebview`)** 안에서 바로 실행됩니다.
  - 최초 실행 시 흑백 나즈나 로딩 스플래시 화면이 표시되며, 앱 창을 닫으면 백그라운드 로컬 서버도 자동으로 깔끔하게 종료됩니다.
- **NAZUNA 전용 앱 아이콘 적용 (`static/nazuna_icon.ico`, `static/nazuna_icon.png`)**
  - 바탕화면 바로가기, 시작 메뉴, Windows 앱 창 타이틀바, 작업 표시줄, 파비콘에 나즈나 전용 아이콘이 모두 적용되었습니다.
- **편집기 수동 보정 기능 3종 & 프론트엔드 분리 (`static/editor.html`, `editor.css`, `editor.js`)**
  - **Undo / Redo (`Ctrl+Z`, `Ctrl+Y` / `Ctrl+Shift+Z`, 최대 30단계):** 박스 이동·리사이즈·회전·텍스트 수정·박스 추가/삭제·지우개 브러시 보정까지 히스토리 스택으로 되돌리기/다시실행 지원.
  - **텍스트 박스 수동 추가/삭제:** `[+ 말풍선 추가]` 모드에서 캔버스를 드래그해 새 텍스트 박스를 생성하고 즉시 대사 입력·식자 가능, `Delete` 키로 즉시 삭제.
  - **인페인팅 수동 지우개 브러시 (`POST /api/editor/inpaint_patch`):** 자동 인페인팅 후 남은 배경 잔상을 브러시 크기 조절 + **[단색 덮기(흰색/스포이드)]** 또는 **[선택 영역 LaMa 부분 재인페인팅]**으로 앱 안에서 바로 보정.
- **다중 페이지 일괄 번역 문맥 유지 (`modules/translate_module.py`)**
  - 다중 페이지 역식 시 직전 페이지의 번역된 대사 마지막 8줄을 다음 페이지 프롬프트에 참고 문맥으로 전달(Gemini API / 로컬 Ollama 양쪽 지원)해 캐릭터 말투와 대화 흐름의 일관성을 유지합니다.
- **중복 대사 차단 2중 안전장치**
  - 번역 직후 근접 동일/유사 대사 자동 삭제(`deduplicate_translated_blocks`) + 식자 직전 정면 충돌(40%↑) 중복 스킵 및 정상 대사 미세 충돌 해소 로직으로 말풍선 중복 겹침을 원천 차단합니다.
- **독립 실행형 포터블 & Windows 설치 파일(`NAZUNA-Setup.exe`) 빌드 파이프라인**
  - `build_portable.py` + `installer/NAZUNA.iss`로 Python이 없는 일반 Windows PC에서도 더블클릭으로 설치·실행 가능한 패키지를 빌드할 수 있습니다.
  - NVIDIA GPU가 없는 PC에서도 에러 없이 자동으로 **CPU 모드**로 폴백되며, 최초 실행 시 빈 `.env`/`glossary.txt`를 자동 생성합니다.

---

## 주요 기능 (v4.0.0)

### 1. AI 말풍선·대사 정밀 탐지 (`RT-DETR-v2` + `manga-ocr`)
- Hugging Face **`ogkalu/comic-text-and-bubble-detector`** (RT-DETR-v2, CUDA/CPU 자동 전환)로 `bubble` / `text_bubble` / `text_free`를 정확히 분리 탐지합니다.
- **독백·나레이션 스마트 포함 모드**: 말풍선 밖 텍스트(`text_free`) 중 손글씨 효과음은 걸러내고 한자 포함 또는 6글자 이상 속마음/나레이션만 자동 포함합니다.
- **4방향(상·하·좌·우) 외곽 여백 문구 자동 분리**: 화 타이틀, 하단 예고, 좌·우측 캐릭터 소개·기둥 문구를 자동 감지해 이미지 바깥에 새 흰색 여백 띠를 안전하게 추가하고, 전체 말풍선 좌표를 자동 동기화합니다.
- **좌·우측 한국어 세로쓰기(위→아래, 오른쪽→왼쪽 열)**: `Pretendard-SemiBold` 폰트와 먹색(`#222222`), 가로형 기호 90도 회전으로 깔끔하게 배치합니다. (단행본 모드 선택 시 외곽 여백 문구만 아예 제거 가능)

### 2. 하이브리드 원문 지우기 (`SimpleLama` CUDA / CPU 자동 폴백)
- 단색 말풍선 내부는 초고속 중앙값 채우기로, 스크린톤·그림 위 대사는 **LaMa 인페인팅**으로 깔끔하게 지웁니다.

### 3. 문맥 기반 한국어 번역 (`Gemini` / 로컬 `Ollama`)
- 페이지 전체 대사를 읽기 순서대로 묶어 번역하며, **다중 페이지 일괄 번역 시 직전 페이지 마지막 대사(8줄)를 참고 문맥으로 자동 연계**해 캐릭터 말투(반말/존댓말)와 흐름을 일관되게 유지합니다.
- **비전(Vision) 문맥 번역** 지원 (표정·상황·말풍선 모양 반영) 및 **`glossary.txt` 용어집/말투 메모** 자동 저장.
- **일본어·한자 잔류 자동 감지 & 재번역 (최대 2회)** 및 **분위기 스타일 5종 자동 분류**(`dialogue`, `shout`, `sfx_heavy`, `sfx_soft`, `title`).

### 4. 스타일별 만화 전용 폰트 · 원본 글자 색상 · 기울기 식자
- 최초 실행 시 무료 상업용 한국어 만화 폰트 9종을 `fonts/`에 자동 다운로드합니다:
  - 일반 대사: `NanumSquareRoundB.ttf` / 외침: `BlackHanSans-Regular.ttf`
  - 강한 효과음: `NanumBrushScript-Regular.ttf` / 가벼운 효과음: `NanumPenScript-Regular.ttf`
  - 제목/나레이션: `DoHyeon-Regular.ttf` · `GowunBatang-Bold.ttf` / 여백·세로쓰기: `Pretendard-SemiBold.otf`
- **원본 글자 색상 자동 유지** · **효과음/제목 기울기(`-45° ~ +45°`) 자동 추출** · **2-Pass 페이지 내 폰트 크기 균일화** · **중복 대사 차단 2중 안전장치**.

### 5. 마우스 인터랙티브 편집기 & 수동 보정 3종 & AI 이미지 교체
- **FastAPI 직접 저장 (`POST /api/editor/save`)** 기반 마우스 편집기에서 드래그 이동, 8방향 크기 조절, 마우스 휠 1px 폰트 조절, 더블클릭 대사 수정, 글자색 컬러 피커, 스타일/개별 폰트/회전 각도 조절, **[가로/세로 전환]**을 실시간으로 편집합니다.
- **수동 보정 3종:** `Ctrl+Z / Ctrl+Y` Undo/Redo(30단계), `[+ 말풍선 추가]` 드래그 박스 생성 및 `Delete` 삭제, **지우개 브러시**(단색 덮기·스포이드·선택 영역 LaMa 부분 재인페인팅).
- **`[AI로 자연스럽게 교체]` / `[원본 복구]`**: 복잡한 배경 위 제목이나 큰 효과음을 Gemini 이미지 편집 모델로 자연스럽게 교체하고 1클릭으로 원복할 수 있습니다.
- **원클릭 프리셋 4종**: `[흑백 만화 기본]`, `[컬러 만화/표지]`, `[작은 대사 정밀 탐지]`, `[단행본 깔끔 모드]`.

---

## 설치 및 실행 방법 (Windows 기준)

### 방법 1: 독립 실행형 설치 파일(`NAZUNA-Setup.exe`) 실행 — Python 불필요 (가장 쉬움)
1. [Releases (`v4.0.0`)](https://github.com/lcala03/manga-auto-translator-/releases/tag/v4.0.0) 페이지에서 아래 **3개 파일을 모두 같은 폴더**에 다운로드하세요:
   - `NAZUNA-Setup.exe`
   - `NAZUNA-Setup-1.bin`
   - `NAZUNA-Setup-2.bin`
2. **`NAZUNA-Setup.exe`만 더블클릭**해 설치하면 바탕화면·시작 메뉴에 **NAZUNA** 아이콘이 생성되며, 클릭 즉시 웹 브라우저 없이 전용 Windows 앱 창으로 실행됩니다.
- **무설치 포터블형 (`NAZUNA-Portable`):** 포터블 폴더의 **`NAZUNA.vbs`**(콘솔 창 없음)를 더블클릭해 바로 실행합니다. *(문제 해결 시 `NAZUNA_debug.bat` 실행)*
- NVIDIA GPU가 없는 PC에서도 자동으로 **CPU 모드**로 전환되어 정상 동작합니다.

---

### 방법 2: 소스 배포판(`NAZUNA-v4.0.0.zip`) 원클릭 자동 설치 & 실행 (Python 3.10 ~ 3.12)
1. [Python 3.10 ~ 3.12](https://www.python.org/downloads/)가 설치되어 있는지 확인하세요. *(설치 시 `Add Python to PATH` 체크 필수)*
2. 압축을 푼 폴더에서 **`run_app.bat`을 더블클릭**하세요.
   - 최초 1회 실행 시 `.venv` 가상환경 생성 → PyTorch(CUDA / 미지원 시 CPU 자동 전환) → 필수 패키지 설치까지 자동으로 진행됩니다. (약 3~5분 소요, 두 번째 실행부터는 바로 켜집니다.)
3. 웹 브라우저 없이 **NAZUNA 전용 Windows 앱 창**이 열리면, 화면 상단에 본인의 [Google AI Studio Gemini API 키](https://aistudio.google.com/apikey)를 입력하거나 로컬 [Ollama](https://ollama.com/)를 선택해 바로 사용하세요. *(앱 창을 닫으면 서버도 자동 종료됩니다.)*

---

### 방법 3: 수동 설치 & 독립 포터블 / `NAZUNA-Setup.exe` 직접 빌드 (개발자용)
```powershell
# 1) 가상환경 생성 및 활성화
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) PyTorch 설치 (NVIDIA CUDA 12.4 기준, GPU가 없으면 --index-url 없이 CPU 버전 설치)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) 필수 패키지 설치 (simple-lama-inpainting은 numpy/Pillow 호환을 위해 --no-deps 권장)
pip install -r requirements.txt
pip install --upgrade "Pillow>=11.0.0" "numpy>=2.0.2" "pywebview>=5.0"

# 4) 데스크톱 앱 실행 (브라우저로 열고 싶을 때만 python app.py)
python desktop_app.py
```

#### 독립 실행형 포터블 & Windows 설치 파일(`NAZUNA-Setup.exe`) 빌드
```powershell
# NVIDIA CUDA 지원 포터블 빌드 (dist/NAZUNA-Portable/ 생성)
python build_portable.py

# CPU 전용 경량 포터블 빌드
python build_portable.py --cpu
```
- PC에 [Inno Setup 6/7](https://jrsoftware.org/isdl.php)이 설치되어 있으면 `build_portable.py` 마지막 단계에서 `installer/NAZUNA.iss`를 자동 컴파일해 `dist/NAZUNA-Setup.exe`까지 한 번에 생성합니다.
- 빌드 시 로컬 `.env`(개인 API 키)와 `glossary.txt`는 코드 레벨에서 100% 강제 제외됩니다.

---

## 보안 안내
- 본 저장소와 배포판에는 개인 API 키(`.env`)나 용어집(`glossary.txt`)이 포함되어 있지 않습니다.
- 최초 실행 시 빈 `.env`와 `glossary.txt`가 자동 생성되며, 앱 UI에서 직접 입력한 API 키는 서버 디스크에 저장되지 않습니다.
