@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $dst='Amane_Lua.cmo3'; $hash='5eda9f17f83418066fb4c5712100efcd9301aec496fcd95d4ef0bf483b61a27a'; if (Test-Path -LiteralPath $dst) { if ((Get-FileHash -LiteralPath $dst).Hash -ne $hash) {throw 'Existing project differs. Back it up first.'} } else { $tmp=Join-Path (Get-Location) ([IO.Path]::GetRandomFileName()); try { $out=[IO.File]::Open($tmp,[IO.FileMode]::CreateNew); try { foreach ($n in 1..10) { $p=Join-Path (Get-Location) ('Amane_Lua.cmo3.{0:D3}' -f $n); $i=[IO.File]::OpenRead($p); try { $i.CopyTo($out) } finally { $i.Dispose() } } } finally { $out.Dispose() }; if ((Get-FileHash -LiteralPath $tmp).Hash -ne $hash) {throw 'Verify the ten project files.'}; [IO.File]::Move($tmp,(Join-Path (Get-Location) $dst)) } finally { if (Test-Path -LiteralPath $tmp) {Remove-Item -LiteralPath $tmp} } }; Write-Host 'SHA-256 OK' $dst"
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" pause
exit /b %result%
