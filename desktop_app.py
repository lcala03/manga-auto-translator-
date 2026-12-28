"""
NAZUNA 데스크톱 전용 앱 런처 (`pywebview` 기반 네이티브 Windows 프로그램 창)

- 외부 웹 브라우저(크롬/엣지 탭) 대신 주소창 없는 독립 Windows 앱 창으로 NAZUNA를 실행합니다.
- 백그라운드에서 FastAPI + Gradio 로컬 서버를 띄우고, 앱 창을 닫으면 서버도 자동으로 종료됩니다.
- 파일 업로드 및 결과 ZIP 다운로드(`ALLOW_DOWNLOADS=True`)를 지원합니다.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
ICON_ICO_PATH = PROJECT_ROOT / "static" / "nazuna_icon.ico"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# pythonw.exe(콘솔 없음) 실행 시 sys.stdout/stderr가 None이어서 uvicorn/print가 크래시하는 현상 방지
# Program Files 등 읽기 전용 경로에서는 %LOCALAPPDATA%\NAZUNA\outputs 로 안전하게 기록
if sys.stdout is None or sys.stderr is None:
    _log_stream = None
    for _cand_dir in (
        PROJECT_ROOT / "outputs",
        Path(os.getenv("LOCALAPPDATA") or Path.home()) / "NAZUNA" / "outputs",
    ):
        try:
            _cand_dir.mkdir(parents=True, exist_ok=True)
            _log_stream = open(_cand_dir / "nazuna_desktop.log", "a", encoding="utf-8", buffering=1)
            break
        except Exception:
            continue
    if _log_stream is None:
        _log_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _log_stream
    if sys.stderr is None:
        sys.stderr = _log_stream

from app import SESSIONS_ROOT, build_ui, create_fastapi_app, ensure_first_run_files

SPLASH_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; user-select: none; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: #f5f5f5;
    background-image: radial-gradient(rgba(17,17,17,0.12) 1px, transparent 1px);
    background-size: 8px 8px;
    color: #111111;
    font-family: "Pretendard", "Malgun Gothic", sans-serif;
    display: flex; align-items: center; justify-content: center;
  }
  .card {
    background: #ffffff;
    border: 2.5px solid #111111;
    box-shadow: 8px 8px 0 #111111;
    padding: 36px 44px;
    max-width: 520px;
    text-align: center;
  }
  h1 { margin: 0 0 6px; font-size: 32px; letter-spacing: 0.08em; }
  .sub { font-size: 13px; color: #444444; margin-bottom: 24px; }
  .spinner {
    width: 34px; height: 34px; margin: 0 auto 18px;
    border: 3.5px solid #e5e5e5; border-top-color: #111111;
    border-radius: 50%; animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .msg { font-size: 14px; font-weight: 700; margin-bottom: 8px; }
  .tip { font-size: 12px; color: #555555; line-height: 1.55; }
</style>
</head>
<body>
  <div class="card">
    <h1>NAZUNA</h1>
    <div class="sub">일본어 만화 자동 역식 스튜디오 v4.0.0</div>
    <div class="spinner"></div>
    <div class="msg">로컬 AI 서버를 준비하고 있습니다...</div>
    <div class="tip">
      최초 실행 시 무료 만화 폰트 및 AI 모델(RT-DETR · manga-ocr · LaMa)을<br />
      자동으로 준비하므로 1~3분 정도 소요될 수 있습니다. 잠시만 기다려 주세요.
    </div>
  </div>
</body>
</html>
"""


def _set_windows_app_id() -> None:
    """Windows 작업 표시줄에서 Python 기본 아이콘 대신 NAZUNA 전용 앱 아이콘을 쓰도록 AppUserModelID를 지정합니다."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NAZUNA.MangaAutoStudio.4")
    except Exception:
        pass


def _apply_win32_window_icon(title: str, ico_path: Path) -> None:
    """실행된 NAZUNA 네이티브 창의 타이틀바·작업표시줄 아이콘을 `nazuna_icon.ico`로 적용합니다."""
    if sys.platform != "win32" or not ico_path.is_file():
        return
    try:
        user32 = ctypes.windll.user32
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        LR_DEFAULTSIZE = 0x0040
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        hicon_big = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 256, 256, LR_LOADFROMFILE)
        hicon_small = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 32, 32, LR_LOADFROMFILE | LR_DEFAULTSIZE)
        if not hicon_big and not hicon_small:
            return

        # 창 핸들이 생성될 때까지 최대 5초 대기 후 아이콘 설정
        for _ in range(25):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                if hicon_big:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
                if hicon_small:
                    user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
                return
            time.sleep(0.2)
    except Exception:
        pass


def _find_free_port(preferred_port: int = 7860, host: str = "127.0.0.1") -> int:
    """기본 포트(7860)가 비어 있으면 사용하고, 이미 사용 중이면 빈 포트를 자동 할당합니다."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex((host, preferred_port)) != 0:
            return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 30.0) -> bool:
    """로컬 FastAPI + Gradio 서버가 응답할 때까지 대기합니다."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="NAZUNA 데스크톱 전용 앱 실행기 (pywebview)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="로컬 서버 호스트 (기본값: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        help="선호 포트 번호 (기본값: 7860, 사용 중이면 자동 할당)",
    )
    parser.add_argument("--width", type=int, default=1440, help="앱 창 기본 너비 (기본값: 1440)")
    parser.add_argument("--height", type=int, default=920, help="앱 창 기본 높이 (기본값: 920)")
    args = parser.parse_args()

    ensure_first_run_files()
    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    port = _find_free_port(args.port, args.host)
    url = f"http://{args.host}:{port}"

    print("\n============================================================")
    print("  NAZUNA v4.0.0 — Neural Auto Zone Understanding & Narrative Adapter")
    print(f"  데스크톱 앱 서버 준비 중... ({url})")
    print("============================================================\n", flush=True)

    server_holder: dict = {"server": None, "thread": None, "error": None}

    def _start_backend() -> None:
        try:
            demo = build_ui()
            demo.queue(default_concurrency_limit=2)
            fastapi_app = create_fastapi_app(demo)
            config = uvicorn.Config(fastapi_app, host=args.host, port=port, log_level="warning")
            srv = uvicorn.Server(config)
            server_holder["server"] = srv
            srv.run()
        except Exception as exc:
            server_holder["error"] = str(exc)
            print(f"[NAZUNA 오류] 백엔드 시작 실패: {exc}", flush=True)

    server_thread = threading.Thread(target=_start_backend, daemon=True)
    server_holder["thread"] = server_thread
    server_thread.start()

    try:
        import webview
    except ImportError:
        print(
            "[NAZUNA 안내] pywebview가 설치되어 있지 않아 기본 브라우저로 실행합니다.\n"
            "전용 앱 창을 사용하려면 `pip install pywebview`를 실행하세요.",
            flush=True,
        )
        if not _wait_for_server(url, timeout=60.0):
            print("[NAZUNA 오류] 로컬 서버 시작 시간이 초과되었습니다.", flush=True)
            sys.exit(1)
        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            if server_holder["server"] is not None:
                server_holder["server"].should_exit = True
        return

    _set_windows_app_id()

    # ZIP 다운로드 및 텍스트 복사/붙여넣기 허용
    webview.settings["ALLOW_DOWNLOADS"] = True

    window_title = "NAZUNA v4.0.0 — Manga Auto Studio"
    window = webview.create_window(
        title=window_title,
        html=SPLASH_HTML,
        width=args.width,
        height=args.height,
        min_size=(1024, 700),
        resizable=True,
        text_select=True,
    )

    def _on_shown() -> None:
        threading.Thread(
            target=_apply_win32_window_icon,
            args=(window_title, ICON_ICO_PATH),
            daemon=True,
        ).start()

        def _wait_and_load() -> None:
            if _wait_for_server(url, timeout=90.0):
                try:
                    window.load_url(url)
                except Exception:
                    pass
            else:
                err_msg = server_holder.get("error") or "로컬 서버 응답 시간이 초과되었습니다."
                print(f"[NAZUNA 오류] {err_msg}", flush=True)

        threading.Thread(target=_wait_and_load, daemon=True).start()

    def _on_closed() -> None:
        print("\n[NAZUNA] 앱 창이 닫혔습니다. 로컬 서버를 종료합니다...", flush=True)
        if server_holder["server"] is not None:
            server_holder["server"].should_exit = True

    window.events.shown += _on_shown
    window.events.closed += _on_closed

    icon_arg = str(ICON_ICO_PATH) if ICON_ICO_PATH.is_file() else None
    try:
        webview.start(gui="edgechromium", debug=False, icon=icon_arg)
    except Exception as exc:
        print(f"[NAZUNA 안내] edgechromium 백엔드 시작 실패({exc}) → 기본 GUI 백엔드로 재시도합니다.", flush=True)
        webview.start(debug=False, icon=icon_arg)

    # 창이 닫힌 뒤 백그라운드 서버와 프로세스를 깔끔하게 정리
    if server_holder["server"] is not None:
        server_holder["server"].should_exit = True
    server_thread.join(timeout=2.0)
    os._exit(0)


if __name__ == "__main__":
    main()
