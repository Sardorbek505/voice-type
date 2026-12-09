# Сборка: .\build.ps1  ->  dist\VoiceType\  (потом Inno Setup: installer.iss)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$work = "D:\vt-build"
& "$root\.venv\Scripts\pyinstaller.exe" --noconfirm --onedir --noconsole --name VoiceType `
  --icon "$root\icon.ico" --add-data "$root\icon.ico;." `
  --workpath "$work\work" --distpath "$work\dist" --specpath "$work" `
  --collect-data faster_whisper `
  --exclude-module av --exclude-module hf_xet --exclude-module matplotlib --exclude-module scipy `
  --exclude-module pandas --exclude-module torch --exclude-module IPython --exclude-module pytest `
  "$root\voice_type.py"
$mb = (Get-ChildItem "$work\dist\VoiceType" -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"{0:N0} MB" -f $mb
