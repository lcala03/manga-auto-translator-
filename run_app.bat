@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ============================================================
echo   NAZUNA - Neural Auto Zone Understanding ^& Narrative Adapter
echo   일본어 만화 자동 역식 스튜디오 (v4.0.0 Desktop App)
echo ============================================================

if exist ".venv\Scripts\python.exe" goto :check_webview

echo [최초 실행] 가상환경 및 필수 패키지를 자동으로 설치합니다. (약 3~5분 소요)
where python >nul 2>nul
if errorlevel 1 goto :no_python

echo [1/4] Python 가상환경(.venv) 생성 중...
python -m venv .venv
if errorlevel 1 goto :venv_fail

echo [2/4] PyTorch (NVIDIA CUDA 12.4) 설치 중...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo [안내] CUDA 버전 설치 실패 - CPU 버전 PyTorch로 설치를 시도합니다...
    ".venv\Scripts\pip.exe" install torch torchvision
)

echo [3/4] 필수 패키지(requirements.txt) 설치 중...
".venv\Scripts\pip.exe" install -r requirements.txt

echo [4/4] Pillow / NumPy 최신 호환 버전 맞추는 중...
".venv\Scripts\pip.exe" install --upgrade "Pillow>=11.0.0" "numpy>=2.0.2"

echo [완료] 최초 설치가 끝났습니다! 이제 NAZUNA 데스크톱 앱을 실행합니다.
goto :run_app

:check_webview
".venv\Scripts\python.exe" -c "import webview" >nul 2>nul
if errorlevel 1 (
    echo [업데이트] 전용 데스크톱 앱 창 모듈^(pywebview^)을 설치합니다...
    ".venv\Scripts\pip.exe" install "pywebview>=5.0"
)
goto :run_app

:no_python
echo [오류] Python이 설치되어 있지 않습니다.
echo https://www.python.org/downloads/ 에서 Python 3.10 ~ 3.12를 먼저 설치해 주세요.
echo (설치 시 반드시 "Add Python to PATH" 체크!)
pause
exit /b 1

:venv_fail
echo [오류] 가상환경 생성에 실패했습니다.
pause
exit /b 1

:run_app
echo   NAZUNA 전용 프로그램 창을 열고 있습니다...
echo   (창을 닫으면 백그라운드 서버도 자동으로 종료됩니다.)
echo ============================================================
".venv\Scripts\python.exe" desktop_app.py
if errorlevel 1 pause
