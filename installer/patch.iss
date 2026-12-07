; Inno Setup 6 script: a small update over an installed AI Reader. Replaces only the program code (ai_reader\,
; launch.pyw, README); the bundled Python, the models and the voices stay, so nothing big is downloaded again.
; Build: ISCC installer\patch.iss   (a few seconds; the result is dist\AI-Reader-Update-<version>.exe, ~2 MB)
#ifndef AppVersion
  #define AppVersion "0.2.1"
#endif
#define AppGuid "{8F6B1C1E-5B7A-4E0B-9C55-A1D0C0FFEE01}"

[Setup]
; the same AppId as the full installer: the update lands in the same folder and the version in
; «Apps and features» changes to this one
AppId={{8F6B1C1E-5B7A-4E0B-9C55-A1D0C0FFEE01}
AppName=AI Reader
AppVersion={#AppVersion}
AppVerName=AI Reader {#AppVersion} (обновление)
AppPublisher=AI Reader
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\AI Reader
UsePreviousAppDir=yes
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=AI-Reader-Update-{#AppVersion}
SetupIconFile=..\ai_reader\icon.ico
UninstallDisplayIcon={app}\ai_reader\icon.ico
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
; the app may be open: ask to close it so the new code is used on the next start
CloseApplications=yes
CloseApplicationsFilter=pythonw.exe,python.exe

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
russian.WelcomeLabel2=Будет установлено обновление AI Reader до версии {#AppVersion}.%n%nЗаменяется только код программы — модели, голоса и настройки остаются, ничего заново не скачивается.

[Files]
Source: "..\ai_reader\*"; DestDir: "{app}\ai_reader"; Excludes: "__pycache__\*,*.pyc"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "launch.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; old code (and its Python caches) goes completely, so no removed module is left behind
Type: filesandordirs; Name: "{app}\ai_reader"

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\launch.pyw"""; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,AI Reader}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\ai_reader"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\voices"

[Code]
function InstalledDir(): String;
begin
  Result := '';
  if not RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#AppGuid}_is1',
                             'InstallLocation', Result) then
    RegQueryStringValue(HKLM, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#AppGuid}_is1',
                        'InstallLocation', Result);
end;

function InitializeSetup(): Boolean;
var
  Dir: String;
begin
  Dir := InstalledDir();
  Result := (Dir <> '') and FileExists(AddBackslash(Dir) + 'python\pythonw.exe');
  if not Result then
    MsgBox('AI Reader не найден на этом компьютере.' + #13#10#13#10 +
           'Это обновление ставится поверх уже установленной программы. ' +
           'Сначала установите полную версию (AI-Reader-Setup-….exe с файлами .bin), потом это обновление.',
           mbError, MB_OK);
end;
