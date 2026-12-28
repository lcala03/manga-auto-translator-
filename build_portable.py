"""
NAZUNA 독립 실행형 포터블 패키지(dist/NAZUNA-Portable/) 및 Inno Setup 설치 파일 빌드 스크립트.

사용법:
  python build_portable.py          # 기본값: NVIDIA CUDA 지원 포터블 빌드 (+ Inno Setup 있으면 Setup.exe 자동 생성)
  python build_portable.py --cpu    # CPU 전용 경량 포터블 빌드 (NVIDIA GPU 없는 PC용)
  python build_portable.py --cuda   # CUDA 12.4 지원 포터블 빌드
  python build_portable.py --skip-inno  # Inno Setup 컴파일 단계 건너뛰기

[보안 원칙]
- 로컬 `.env`(개인 API 키)와 `glossary.txt`, `.venv`, `__pycache__`, `.git`, `outputs/` 등
  민감/개발용 파일은 화이트리스트 + 블랙리스트 2중 검증으로 절대 포함되지 않습니다.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
DIST_DIR = PROJECT_ROOT / "dist"
PORTABLE_DIR = DIST_DIR / "NAZUNA-Portable"
PYTHON_EMBED_DIR = PORTABLE_DIR / "python_embed"
BUILD_CACHE_DIR = PROJECT_ROOT / "build_cache"
ISS_SCRIPT_PATH = PROJECT_ROOT / "installer" / "NAZUNA.iss"

# Python 3.12.10 공식 Windows 64-bit Embeddable Package
PYTHON_EMBED_VERSION = "3.12.10"
PYTHON_EMBED_ZIP_NAME = f"python-{PYTHON_EMBED_VERSION}-embed-amd64.zip"
PYTHON_EMBED_URL = f"https://www.python.org/ftp/python/{PYTHON_EMBED_VERSION}/{PYTHON_EMBED_ZIP_NAME}"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

# 포터블에 복사할 엄격한 화이트리스트
WHITELIST_ROOT_FILES = [
    "app.py",
    "desktop_app.py",
    "requirements.txt",
    "README.md",
    ".env.example",
    ".gitignore",
]

WHITELIST_DIRS = [
    "modules",
    "static",
]

# 절대 포함 금지 블랙리스트 (파일명 또는 경로 세그먼트)
FORBIDDEN_NAMES = {
    ".env",
    "glossary.txt",
    ".venv",
    "__pycache__",
    ".git",
    "dist",
    "build_cache",
    "HANDOFF.md",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo"}


def _download_with_cache(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        print(f"[캐시 사용] {dest.name}", flush=True)
        return dest
    print(f"[다운로드] {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"[다운로드 완료] {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)
    return dest


def _run(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print(f"[실행] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if res.returncode != 0:
        raise RuntimeError(f"명령 실행 실패 (exit={res.returncode}): {' '.join(cmd)}")


def setup_embedded_python() -> Path:
    """1~2단계: Python 3.12 Embeddable 압축 해제, ._pth 수정, pip 설치."""
    embed_zip = _download_with_cache(PYTHON_EMBED_URL, BUILD_CACHE_DIR / PYTHON_EMBED_ZIP_NAME)
    get_pip_py = _download_with_cache(GET_PIP_URL, BUILD_CACHE_DIR / "get-pip.py")

    if PYTHON_EMBED_DIR.exists():
        print(f"[정리] 기존 {PYTHON_EMBED_DIR} 삭제 중...", flush=True)
        shutil.rmtree(PYTHON_EMBED_DIR)
    PYTHON_EMBED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[압축 해제] {embed_zip.name} -> {PYTHON_EMBED_DIR}", flush=True)
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(PYTHON_EMBED_DIR)

    # python312._pth 수정: `import site` 주석 해제 + 앱 루트(`..`) 추가
    pth_files = list(PYTHON_EMBED_DIR.glob("python*._pth"))
    if not pth_files:
        raise FileNotFoundError(f"python*._pth 파일을 찾을 수 없습니다: {PYTHON_EMBED_DIR}")
    pth_path = pth_files[0]
    lines = pth_path.read_text(encoding="utf-8").splitlines()
    new_lines: List[str] = []
    has_parent = False
    has_site_packages = False
    has_import_site = False
    for ln in lines:
        stripped = ln.strip()
        if stripped in ("#import site", "import site"):
            new_lines.append("import site")
            has_import_site = True
        else:
            new_lines.append(ln)
            if stripped == "..":
                has_parent = True
            if stripped.lower() in ("lib\\site-packages", "lib/site-packages"):
                has_site_packages = True
    if not has_parent:
        new_lines.insert(0, "..")
    if not has_site_packages:
        new_lines.append("Lib\\site-packages")
    if not has_import_site:
        new_lines.append("import site")
    pth_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"[설정 완료] {pth_path.name} 패치 완료 (.. + Lib\\site-packages + import site)", flush=True)

    python_exe = PYTHON_EMBED_DIR / "python.exe"
    if not python_exe.is_file():
        raise FileNotFoundError(f"임베디드 python.exe가 없습니다: {python_exe}")

    # get-pip.py로 임베디드 전용 pip 설치
    _run([str(python_exe), str(get_pip_py), "--no-warn-script-location"])
    return python_exe


def install_dependencies(python_exe: Path, target: str) -> None:
    """3단계: PyTorch(--cuda 또는 --cpu) + requirements.txt 의존성 설치."""
    pip_base = [str(python_exe), "-m", "pip", "install", "--no-warn-script-location"]

    if target == "cpu":
        print("[의존성 1/4] PyTorch (CPU 전용) 설치 중...", flush=True)
        _run(pip_base + ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        print("[의존성 1/4] PyTorch (NVIDIA CUDA 12.4 지원) 설치 중...", flush=True)
        _run(pip_base + ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124"])

    # simple-lama-inpainting은 구버전 numpy<2.0 / Pillow<10을 요구하므로 분리 설치(--no-deps)
    req_lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    normal_reqs: List[str] = []
    lama_reqs: List[str] = []
    for raw in req_lines:
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.lower().startswith("simple-lama-inpainting"):
            lama_reqs.append(ln)
        else:
            normal_reqs.append(ln)

    print(f"[의존성 2/4] 핵심 패키지 {len(normal_reqs)}종 설치 중...", flush=True)
    if normal_reqs:
        _run(pip_base + normal_reqs)

    print("[의존성 3/4] simple-lama-inpainting (--no-deps) 설치 중...", flush=True)
    if lama_reqs:
        _run(pip_base + ["--no-deps"] + lama_reqs)

    print("[의존성 4/4] Python 3.12 호환 패키지(Pillow / NumPy / pywebview) 보강 중...", flush=True)
    _run(pip_base + ["--upgrade", "Pillow>=11.0.0", "numpy>=2.0.2", "pywebview>=5.0"])


def copy_app_sources() -> None:
    """4단계: 화이트리스트 기반 소스 파일 선별 복사 (민감 파일 엄격 제외)."""
    print("[소스 복사] 앱 소스 파일을 포터블 폴더로 선별 복사 중...", flush=True)

    for fname in WHITELIST_ROOT_FILES:
        if fname in FORBIDDEN_NAMES:
            continue
        src = PROJECT_ROOT / fname
        if src.is_file():
            shutil.copy2(src, PORTABLE_DIR / fname)

    for dname in WHITELIST_DIRS:
        src_dir = PROJECT_ROOT / dname
        dst_dir = PORTABLE_DIR / dname
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            if any(part in FORBIDDEN_NAMES for part in p.parts):
                continue
            if p.suffix.lower() in FORBIDDEN_SUFFIXES:
                continue
            rel = p.relative_to(src_dir)
            dst = dst_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

    # 샘플 이미지 1종만 선택 복사 (있을 경우)
    sample_src = PROJECT_ROOT / "samples" / "test.png"
    sample_dst_dir = PORTABLE_DIR / "samples"
    sample_dst_dir.mkdir(parents=True, exist_ok=True)
    if sample_src.is_file():
        shutil.copy2(sample_src, sample_dst_dir / "test.png")

    # 빈 작업 디렉터리 생성
    for empty_dir in ("outputs", "models", "fonts"):
        d = PORTABLE_DIR / empty_dir
        d.mkdir(parents=True, exist_ok=True)


def create_launchers() -> None:
    """5단계: 콘솔 창 없는 실행기(NAZUNA.vbs)와 문제 해결용(NAZUNA_debug.bat) 생성."""
    vbs_content = (
        'Set fso = CreateObject("Scripting.FileSystemObject")\r\n'
        'Set shell = CreateObject("WScript.Shell")\r\n'
        'baseDir = fso.GetParentFolderName(WScript.ScriptFullName)\r\n'
        'shell.CurrentDirectory = baseDir\r\n'
        'pythonw = baseDir & "\\python_embed\\pythonw.exe"\r\n'
        'If Not fso.FileExists(pythonw) Then pythonw = baseDir & "\\python_embed\\python.exe"\r\n'
        'cmd = Chr(34) & pythonw & Chr(34) & " " & Chr(34) & baseDir & "\\desktop_app.py" & Chr(34)\r\n'
        'shell.Run cmd, 1, False\r\n'
    )
    (PORTABLE_DIR / "NAZUNA.vbs").write_text(vbs_content, encoding="ascii")

    debug_bat = (
        "@echo off\r\n"
        "chcp 65001 > nul\r\n"
        'cd /d "%~dp0"\r\n'
        "echo ============================================================\r\n"
        "echo   NAZUNA v4.0.0 Portable (Debug Console Mode)\r\n"
        "echo   문제 발생 시 아래 로그를 확인해 주세요.\r\n"
        "echo ============================================================\r\n"
        '"python_embed\\python.exe" desktop_app.py\r\n'
        "if errorlevel 1 (\r\n"
        "    echo.\r\n"
        "    echo [오류] 프로그램이 비정상 종료되었습니다. 위 메시지를 확인해 주세요.\r\n"
        "    pause\r\n"
        ")\r\n"
    )
    (PORTABLE_DIR / "NAZUNA_debug.bat").write_text(debug_bat, encoding="utf-8")
    print("[런처 생성] NAZUNA.vbs (콘솔 없음) 및 NAZUNA_debug.bat (디버그용) 생성 완료", flush=True)


def verify_no_sensitive_files() -> None:
    """포터블 결과물 전체를 재귀 검사해 민감 파일(.env, glossary.txt 등) 혼입을 100% 차단 검증."""
    violations: List[str] = []
    for p in PORTABLE_DIR.rglob("*"):
        rel = p.relative_to(PORTABLE_DIR)
        # python_embed 내부 서드파티 패키지는 제외하고 앱 영역 검사 + 루트 전역 .env/glossary.txt 검사
        if p.name in (".env", "glossary.txt"):
            violations.append(str(rel))
        elif rel.parts and rel.parts[0] != "python_embed":
            if any(part in FORBIDDEN_NAMES for part in rel.parts):
                violations.append(str(rel))
            elif p.is_file() and p.suffix.lower() in FORBIDDEN_SUFFIXES:
                violations.append(str(rel))
    if violations:
        raise RuntimeError(f"[보안 검증 실패] 금지 파일이 포터블 폴더에 발견되었습니다: {violations}")
    print("[보안 검증 통과] .env / glossary.txt / 개발용 파일 0건 확인 완료!", flush=True)


def find_iscc() -> Optional[Path]:
    """시스템에 설치된 Inno Setup 컴파일러(ISCC.exe) 경로를 탐색합니다."""
    candidates = [
        Path(r"C:\Program Files\Inno Setup 7\ISCC.exe"),
        Path(r"C:\Program Files (x86)\Inno Setup 7\ISCC.exe"),
        Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 7" / "ISCC.exe",
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    which = shutil.which("ISCC") or shutil.which("iscc")
    return Path(which) if which else None


def compile_inno_setup() -> None:
    """Inno Setup(ISCC.exe)이 설치되어 있으면 dist/NAZUNA-Setup.exe를 자동 컴파일합니다."""
    if not ISS_SCRIPT_PATH.is_file():
        print(f"[Inno Setup 안내] 스크립트가 없습니다: {ISS_SCRIPT_PATH}", flush=True)
        return

    iscc = find_iscc()
    if not iscc:
        print(
            "\n[Inno Setup 안내] 시스템에서 Inno Setup 6 (ISCC.exe)를 찾지 못했습니다.\n"
            "  설치 파일(dist\\NAZUNA-Setup.exe)을 생성하려면 아래 순서대로 진행해 주세요:\n"
            "  1) https://jrsoftware.org/isdl.php 에서 Inno Setup 6 설치\n"
            f'  2) "C:\\Program Files (x86)\\Inno Setup 6\\ISCC.exe" "{ISS_SCRIPT_PATH}" 실행\n'
            "     (또는 `python build_portable.py` 재실행 시 자동 컴파일됩니다.)",
            flush=True,
        )
        return

    print(f"[Inno Setup] 설치 파일 컴파일 시작: {iscc}", flush=True)
    _run([str(iscc), str(ISS_SCRIPT_PATH)], cwd=PROJECT_ROOT)
    setup_exe = DIST_DIR / "NAZUNA-Setup.exe"
    if setup_exe.is_file():
        print(
            f"[Inno Setup 완료] 설치 파일 생성됨: {setup_exe} ({setup_exe.stat().st_size / (1024**2):.1f} MB)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="NAZUNA 독립 실행형 포터블 & 설치 파일 빌더")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cuda", action="store_true", help="NVIDIA CUDA 12.4 지원 빌드 (기본값)")
    group.add_argument("--cpu", action="store_true", help="CPU 전용 경량 빌드")
    parser.add_argument("--skip-inno", action="store_true", help="Inno Setup 자동 컴파일 건너뛰기")
    parser.add_argument("--skip-pip", action="store_true", help="이미 python_embed가 있을 때 pip 설치 생략")
    args = parser.parse_args()

    target = "cpu" if args.cpu else "cuda"
    print("============================================================")
    print(f"  NAZUNA v4.0.0 포터블 빌드 시작 (타깃: {target.upper()})")
    print(f"  출력 경로: {PORTABLE_DIR}")
    print("============================================================", flush=True)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    PORTABLE_DIR.mkdir(parents=True, exist_ok=True)

    if args.skip_pip and (PYTHON_EMBED_DIR / "python.exe").is_file():
        python_exe = PYTHON_EMBED_DIR / "python.exe"
        print(f"[건너뜀] 기존 python_embed 재사용: {python_exe}", flush=True)
    else:
        python_exe = setup_embedded_python()
        install_dependencies(python_exe, target=target)

    copy_app_sources()
    create_launchers()
    verify_no_sensitive_files()

    if not args.skip_inno:
        compile_inno_setup()

    print("\n============================================================")
    print(f"  [완료] 포터블 패키지 준비 완료: {PORTABLE_DIR}")
    print("  - 일반 실행: NAZUNA.vbs (콘솔 창 없음)")
    print("  - 문제 해결: NAZUNA_debug.bat (콘솔 로그 표시)")
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
