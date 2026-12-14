# One-command isolated setup for Windows: local .venv + pinned arduino-cli + cores.
# Nothing global, no admin required, the Arduino IDE is untouched.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$Venv = Join-Path $Root ".venv"
$Tools = Join-Path $Root ".tools\arduino"

Write-Host "==> checking Python"
& $Python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10+ is required" }

if (-not (Test-Path $Venv)) {
    Write-Host "==> creating .venv"
    & $Python -m venv $Venv
}
$Py = Join-Path $Venv "Scripts\python.exe"

Write-Host "==> installing Python dependencies (bench extra, no PyTorch)"
& $Py -m pip install --upgrade pip | Out-Null
& $Py -m pip install -r requirements.txt
& $Py -m pip install -e . --no-deps

New-Item -ItemType Directory -Force -Path $Tools | Out-Null

$info = & $Py -c @"
import yaml
data = yaml.safe_load(open('config/toolchain.lock.yaml'))
asset = data['arduino_cli']['assets']['windows_amd64']
print(data['arduino_cli']['version'])
print(asset['archive'])
print(asset['sha256'])
"@
$Version, $Asset, $Sha = $info

$Cli = Join-Path $Tools "arduino-cli.exe"
if (-not (Test-Path $Cli)) {
    Write-Host "==> downloading arduino-cli $Version"
    $Url = "https://github.com/arduino/arduino-cli/releases/download/v$Version/$Asset"
    $Zip = Join-Path $env:TEMP $Asset
    Invoke-WebRequest -Uri $Url -OutFile $Zip
    $hash = (Get-FileHash -Algorithm SHA256 $Zip).Hash.ToLower()
    if ($hash -ne $Sha) { throw "sha256 mismatch for $Asset" }
    Expand-Archive -Path $Zip -DestinationPath $Tools -Force
    Remove-Item $Zip
}

$Cfg = Join-Path $Tools "arduino-cli.yaml"
if (-not (Test-Path $Cfg)) {
@"
directories:
  data: $($Tools -replace '\\','/')/data
  downloads: $($Tools -replace '\\','/')/staging
  user: $($Tools -replace '\\','/')/user
"@ | Set-Content -Path $Cfg -Encoding ASCII
}

Write-Host "==> installing pinned cores"
& $Cli --config-file $Cfg core update-index | Out-Null
& $Py -c @"
import yaml
data = yaml.safe_load(open('config/toolchain.lock.yaml'))
for core, version in data['cores'].items():
    if version:
        print(core, version)
"@ | ForEach-Object {
    $parts = $_ -split ' '
    & $Cli --config-file $Cfg core install "$($parts[0])@$($parts[1])"
}

Write-Host "==> done. Next:"
Write-Host "  .\.venv\Scripts\tinylm doctor"
Write-Host "  .\.venv\Scripts\tinylm run --board sim --suite smoke"
Write-Host "If the board is not detected, install the CH340/CP210x driver and close the serial monitor."
