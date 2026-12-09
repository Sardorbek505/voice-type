; Установщик Voice Type. Сборка: сначала build.ps1, затем ISCC installer.iss -> D:\vt-build\out\VoiceType-Setup.exe
#define AppName "Voice Type"
#define AppVersion "1.0.0"
#define Dist "D:\vt-build\dist\VoiceType"

[Setup]
AppId={{B7E0C9A4-5D1E-4F8A-9C2B-6A3D2E7F1A10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=D:\vt-build\out
OutputBaseFilename=VoiceType-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\VoiceType.exe
WizardImageFile=design\wiz_164.bmp,design\wiz_192.bmp,design\wiz_246.bmp,design\wiz_328.bmp
WizardSmallImageFile=design\small_55.bmp,design\small_64.bmp,design\small_83.bmp,design\small_110.bmp
WizardStyle=modern
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "autostart"; Description: "Запускать вместе с Windows"; Flags: checkedonce

[Files]
Source: "{#Dist}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\VoiceType.exe"
Name: "{group}\Удалить {#AppName}"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "VoiceType"; \
  ValueData: """{app}\VoiceType.exe"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\VoiceType.exe"; Description: "Запустить Voice Type"; Flags: nowait postinstall skipifsilent

[Code]
procedure StopApp();
var R: Integer;
begin
  Exec('taskkill.exe', '/f /im VoiceType.exe', '', SW_HIDE, ewWaitUntilTerminated, R);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopApp();
  Result := '';
end;

function InitializeUninstall(): Boolean;
begin
  StopApp();
  Result := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    if MsgBox('Удалить и скачанные модели с настройками (около 2 ГБ)?', mbConfirmation, MB_YESNO) = IDYES then
      DelTree(ExpandConstant('{localappdata}\VoiceType'), True, True, True);
end;
