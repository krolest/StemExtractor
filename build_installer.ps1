<#
Builds StemExtractor-Setup.exe on Windows: FFmpeg -> PyInstaller -> Inno Setup.
The GitHub Actions workflow does the same steps; this script is the reproducible local equivalent.
  powershell -ExecutionPolicy Bypass -File build_installer.ps1 [-Version 1.0.0]
#>
param([string]$Version = "0.1.0")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not ((Test-Path "bin\ffmpeg.exe") -and (Test-Path "bin\ffprobe.exe"))) {
  Write-Host "Downloading FFmpeg..."
  New-Item -ItemType Directory -Force -Path bin, .cache | Out-Null
  $zip = ".cache\ffmpeg.zip"
  Invoke-WebRequest "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip" -OutFile $zip
  Expand-Archive $zip -DestinationPath .cache\ffmpeg -Force
  Get-ChildItem .cache\ffmpeg -Recurse -Include ffmpeg.exe, ffprobe.exe | Copy-Item -Destination bin -Force
}
if (-not (Test-Path "bin\uv.exe")) {
  New-Item -ItemType Directory -Force -Path bin, .cache | Out-Null
  Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip" -OutFile .cache\uv.zip
  Expand-Archive .cache\uv.zip -DestinationPath .cache\uv -Force
  Copy-Item .cache\uv\uv.exe bin\uv.exe -Force
}
if (-not (Test-Path "redist\vc_redist.x64.exe")) {
  New-Item -ItemType Directory -Force -Path redist | Out-Null
  Invoke-WebRequest "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile "redist\vc_redist.x64.exe"
}

python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
$env:STEMEXTRACTOR_VERSION = $Version
pyinstaller --noconfirm --clean StemExtractor.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$iscc = Get-ChildItem "C:\Program Files*\Inno Setup*\ISCC.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $iscc) { throw "Inno Setup not found. Install it from https://jrsoftware.org/isdl.php" }
& $iscc "/DAppVersion=$Version" ".\installer.iss"
if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }

$out = "dist\Installer\StemExtractor-Setup.exe"
$hash = (Get-FileHash $out -Algorithm SHA256).Hash
"{0}  {1}" -f $hash, (Split-Path $out -Leaf) | Set-Content "dist\Installer\StemExtractor-Setup.exe.sha256"
Write-Host "Built $out ($([math]::Round((Get-Item $out).Length/1MB,1)) MB) SHA-256 $hash"
