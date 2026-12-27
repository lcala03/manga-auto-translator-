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

from app import SESSIONS_ROOT, build_ui, create_fastapi_app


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

    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    port = _find_free_port(args.port, args.host)
    url = f"http://{args.host}:{port}"

    print("\n============================================================")
    print("  NAZUNA v4.0.0 — Neural Auto Zone Understanding & Narrative Adapter")
    print(f"  데스크톱 앱 서버 준비 중... ({url})")
    print("============================================================\n", flush=True)

    demo = build_ui()
    demo.queue(default_concurrency_limit=2)
    fastapi_app = create_fastapi_app(demo)

    config = uvicorn.Config(fastapi_app, host=args.host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not _wait_for_server(url, timeout=30.0):
        print("[NAZUNA 오류] 로컬 서버 시작 시간이 초과되었습니다.", flush=True)
        server.should_exit = True
        sys.exit(1)

    try:
        import webview
    except ImportError:
        print(
            "[NAZUNA 안내] pywebview가 설치되어 있지 않아 기본 브라우저로 실행합니다.\n"
            "전용 앱 창을 사용하려면 `pip install pywebview`를 실행하세요.",
            flush=True,
        )
        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
        return

    _set_windows_app_id()

    # ZIP 다운로드 및 텍스트 복사/붙여넣기 허용
    webview.settings["ALLOW_DOWNLOADS"] = True

    window_title = "NAZUNA v4.0.0 — Manga Auto Studio"
    window = webview.create_window(
        title=window_title,
        url=url,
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

    def _on_closed() -> None:
        print("\n[NAZUNA] 앱 창이 닫혔습니다. 로컬 서버를 종료합니다...", flush=True)
        server.should_exit = True

    window.events.shown += _on_shown
    window.events.closed += _on_closed

    icon_arg = str(ICON_ICO_PATH) if ICON_ICO_PATH.is_file() else None
    try:
        webview.start(gui="edgechromium", debug=False, icon=icon_arg)
    except Exception as exc:
        print(f"[NAZUNA 안내] edgechromium 백엔드 시작 실패({exc}) → 기본 GUI 백엔드로 재시도합니다.", flush=True)
        webview.start(debug=False, icon=icon_arg)

    # 창이 닫힌 뒤 백그라운드 서버와 프로세스를 깔끔하게 정리
    server.should_exit = True
    server_thread.join(timeout=2.0)
    os._exit(0)


if __name__ == "__main__":
    main()
