; ==============================================================================
; NAZUNA v4.0.0 — Inno Setup 6 설치 마법사 스크립트
; 입력 폴더: ..\dist\NAZUNA-Portable\*
; 출력 파일: ..\dist\NAZUNA-Setup.exe
; ==============================================================================

#define MyAppName "NAZUNA"
#define MyAppFullName "NAZUNA — 일본어 만화 자동 역식 스튜디오"
#define MyAppVersion "4.0.0"
#define MyAppPublisher "NAZUNA Studio"
#define MyAppURL "https://github.com/lcala03/manga-auto-translator-"
#define MyAppLauncher "NAZUNA.vbs"
#define MyAppDebugLauncher "NAZUNA_debug.bat"

[Setup]
AppId={{7B4E2D8C-9F3A-4C12-8A6E-400000004000}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist\release_setup
OutputBaseFilename=NAZUNA-Setup
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
SetupIconFile=..\static\nazuna_icon.ico
UninstallDisplayIcon={app}\static\nazuna_icon.ico
UninstallDisplayName={#MyAppFullName} {#MyAppVersion}
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "바탕화면에 {#MyAppName} 바로가기 만들기"; GroupDescription: "추가 바로가기:"; Flags: checkedonce

[Files]
; 포터블 패키지 전체 복사 (build_portable.py에서 .env 및 glossary.txt는 이미 강제 제외됨)
Source: "..\dist\NAZUNA-Portable\*"; DestDir: "{app}"; Excludes: ".env,glossary.txt,*.pyc,__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
; Program Files 설치 시에도 일반 사용자 권한으로 출력/설정 파일 저장 가능하도록 권한 부여
Name: "{app}\outputs"; Permissions: users-modify
Name: "{app}\models"; Permissions: users-modify
Name: "{app}\fonts"; Permissions: users-modify

[Icons]
; 시작 메뉴 바로가기 (나즈나 아이콘 적용)
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppLauncher}"; WorkingDir: "{app}"; IconFilename: "{app}\static\nazuna_icon.ico"; Comment: "{#MyAppFullName}"
Name: "{group}\{#MyAppName} (디버그 콘솔)"; Filename: "{app}\{#MyAppDebugLauncher}"; WorkingDir: "{app}"; IconFilename: "{app}\static\nazuna_icon.ico"; Comment: "문제 해결용 콘솔 로그 모드로 실행"
Name: "{group}\{#MyAppName} 제거"; Filename: "{uninstallexe}"

; 바탕화면 바로가기 (나즈나 아이콘 적용)
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppLauncher}"; WorkingDir: "{app}"; IconFilename: "{app}\static\nazuna_icon.ico"; Tasks: desktopicon; Comment: "{#MyAppFullName}"

[Run]
; 설치 완료 후 바로 실행 체크박스
Filename: "{app}\{#MyAppLauncher}"; Description: "{#MyAppName} 바로 실행"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent shellexec

[UninstallDelete]
; 실행 중 생성된 임시 캐시·출력 폴더 정리 (사용자 .env/glossary.txt 포함 깔끔히 제거)
Type: filesandordirs; Name: "{app}\outputs"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\modules\__pycache__"
