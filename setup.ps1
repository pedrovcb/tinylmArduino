# One-command isolated setup for Windows: local .venv + pinned arduino-cli + cores.
# Nothing global, no admin required, the Arduino IDE is untouched.
#
#   .\setup.ps1                  # venv + Python deps + arduino-cli + cores
#   .\setup.ps1 -ToolsOnly       # only the pinned arduino-cli + cores (needs PyYAML)
#   .\setup.ps1 -SkipToolchain   # only the venv and Python deps
#
# If Windows blocks the script:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
param(
    [switch]$ToolsOnly,
    [switch]$SkipToolchain
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Say($message) { Write-Host "==> $message" -ForegroundColor Cyan }
function Fail($message) { Write-Host "error: $message" -ForegroundColor Red; exit 1 }

# Windows PowerShell 5.1 turns native stderr into a terminating error when
# $ErrorActionPreference is "Stop". These helpers run native tools with stderr
# tolerated, avoid output leaking into the return value, and return the exit
# code explicitly so callers can decide what to do.
function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [switch]$Quiet
    )
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($Quiet) {
            & $FilePath @ArgumentList 2>&1 | Out-Null
        } else {
            & $FilePath @ArgumentList | Out-Host
        }
    } finally {
        $code = $LASTEXITCODE
        $ErrorActionPreference = $previous
    }
    return $code
}

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @()
    )
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = @(& $FilePath @ArgumentList)
    } finally {
        $code = $LASTEXITCODE
        $ErrorActionPreference = $previous
    }
    return [pscustomobject]@{ ExitCode = $code; Output = $output }
}

$Venv = Join-Path $Root ".venv"
$Tools = Join-Path $Root ".tools\arduino"
$ToolsExe = Join-Path $Tools "arduino-cli.exe"
$Cfg = Join-Path $Tools "arduino-cli.yaml"

# ---------------------------------------------------------------- Python
function Find-Python {
    if ($env:PYTHON) { return $env:PYTHON }
    if (Get-Command py -ErrorAction SilentlyContinue) { return "py" }
    if (Get-Command python -ErrorAction SilentlyContinue) { return "python" }
    Fail "Python 3.10+ not found. Install it from python.org and tick 'Add python.exe to PATH'."
}

if (-not $ToolsOnly) {
    $python = Find-Python
    Say "using Python: $python"
    $versionArgs = if ($python -eq "py") { @("-3", "-c", "import sys; print(sys.version)") } else { @("-c", "import sys; print(sys.version)") }
    $code = Invoke-Native -FilePath $python -ArgumentList $versionArgs
    if ($code -ne 0) { Fail "Python 3.10+ is required (py -3 or python)." }

    if (-not (Test-Path $Venv)) {
        Say "creating .venv"
        if ($python -eq "py") {
            $code = Invoke-Native -FilePath "py" -ArgumentList @("-3", "-m", "venv", $Venv)
        } else {
            $code = Invoke-Native -FilePath "python" -ArgumentList @("-m", "venv", $Venv)
        }
        if ($code -ne 0) { Fail "could not create .venv" }
    }
    $py = Join-Path $Venv "Scripts\python.exe"
    Say "installing Python dependencies (bench extra, no PyTorch)"
    [void](Invoke-Native -FilePath $py -ArgumentList @("-m", "pip", "install", "--upgrade", "pip") -Quiet)

    $lockCode = Invoke-Native -FilePath $py -ArgumentList @("-m", "pip", "install", "--require-hashes", "-r", "requirements.lock") -Quiet
    if ($lockCode -ne 0) {
        Say "lock hashes do not apply to this machine; falling back to requirements.txt"
        $code = Invoke-Native -FilePath $py -ArgumentList @("-m", "pip", "install", "-r", "requirements.txt")
        if ($code -ne 0) { Fail "pip install failed" }
    }
    $code = Invoke-Native -FilePath $py -ArgumentList @("-m", "pip", "install", "-e", ".", "--no-deps")
    if ($code -ne 0) { Fail "editable install failed" }
} else {
    $py = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
    $code = Invoke-Native -FilePath $py -ArgumentList @("-c", "import yaml") -Quiet
    if ($code -ne 0) { Fail "-ToolsOnly needs PyYAML: $py -m pip install pyyaml" }
    Say "tools-only mode: skipping .venv and Python dependencies"
}

if ($SkipToolchain) {
    Say "done (toolchain skipped). Activate with: .\.venv\Scripts\Activate.ps1"
    exit 0
}

# ------------------------------------------------------------ arduino-cli
New-Item -ItemType Directory -Force -Path $Tools | Out-Null

$readLock = @"
import platform, sys, yaml
data = yaml.safe_load(open('config/toolchain.lock.yaml'))
asset = data['arduino_cli']['assets']['windows_amd64']
print(data['arduino_cli']['version'])
print(asset['archive'])
print(asset['sha256'])
"@
$infoResult = Invoke-NativeCapture -FilePath $py -ArgumentList @("-c", $readLock)
if ($infoResult.ExitCode -ne 0) { Fail "could not read config/toolchain.lock.yaml" }
$info = @($infoResult.Output | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
if ($info.Count -lt 3) { Fail "could not read config/toolchain.lock.yaml" }
$Version = $info[0]
$Asset = $info[1]
$Sha = $info[2]
if (-not $Version) { Fail "could not read the pinned arduino-cli version" }

if (Test-Path $ToolsExe) {
    $verResult = Invoke-NativeCapture -FilePath $ToolsExe -ArgumentList @("version")
    $installed = ($verResult.Output | ForEach-Object { "$_" }) -join " "
    if ($verResult.ExitCode -eq 0 -and $installed -match [regex]::Escape($Version)) {
        Say "arduino-cli $Version already installed"
    } else {
        Remove-Item $ToolsExe -Force
    }
}

if (-not (Test-Path $ToolsExe)) {
    Say "downloading arduino-cli $Version ($Asset)"
    $Url = "https://github.com/arduino/arduino-cli/releases/download/v$Version/$Asset"
    $Zip = Join-Path $env:TEMP $Asset
    Invoke-WebRequest -Uri $Url -OutFile $Zip -UseBasicParsing
    $hash = (Get-FileHash -Algorithm SHA256 -Path $Zip).Hash.ToLower()
    if ($hash -ne $Sha.ToLower()) {
        Remove-Item $Zip -Force
        Fail "sha256 mismatch for $Asset (expected $Sha, got $hash)"
    }
    Expand-Archive -Path $Zip -DestinationPath $Tools -Force
    Remove-Item $Zip -Force
}

if (-not (Test-Path $Cfg)) {
    $dataDir = (Join-Path $Tools "data").Replace("\", "/")
    $downloads = (Join-Path $Tools "staging").Replace("\", "/")
    $userDir = (Join-Path $Tools "user").Replace("\", "/")
    @"
directories:
  data: $dataDir
  downloads: $downloads
  user: $userDir
"@ | Set-Content -Path $Cfg -Encoding ASCII
}

Say "installing pinned cores into .tools\arduino"
$code = Invoke-Native -FilePath $ToolsExe -ArgumentList @("--config-file", $Cfg, "core", "update-index") -Quiet
if ($code -ne 0) { Fail "could not update the Arduino core index" }

$readCores = @"
import yaml
data = yaml.safe_load(open('config/toolchain.lock.yaml'))
for core, version in data['cores'].items():
    if version:
        print(core, version)
"@
$coresResult = Invoke-NativeCapture -FilePath $py -ArgumentList @("-c", $readCores)
if ($coresResult.ExitCode -ne 0) { Fail "could not read config/toolchain.lock.yaml" }
foreach ($line in $coresResult.Output) {
    $text = "$line".Trim()
    if (-not $text) { continue }
    $parts = $text -split '\s+'
    if ($parts.Count -lt 2) { continue }
    $coreSpec = "$($parts[0])@$($parts[1])"
    $code = Invoke-Native -FilePath $ToolsExe -ArgumentList @("--config-file", $Cfg, "core", "install", $coreSpec) -Quiet
    if ($code -ne 0) { Fail "could not install core $coreSpec" }
    Say "  $coreSpec"
}

@"
# dot-source this to put the pinned arduino-cli first on PATH
`$env:PATH = "$Tools;`$env:PATH"
`$env:ARDUINO_DIRECTORIES_DATA = "$Tools\data"
`$env:ARDUINO_DIRECTORIES_USER = "$Tools\user"
"@ | Set-Content -Path (Join-Path $Root ".tools\env.ps1") -Encoding ASCII

$env:PATH = "$Tools;$env:PATH"

Say "done. Next steps (no need to activate the venv):"
Write-Host "  .\tinylm.cmd doctor"
Write-Host "  .\tinylm.cmd detect"
Write-Host "  .\tinylm.cmd run --board sim --suite smoke"
Write-Host "  .\tinylm.cmd run --board auto --suite standard --confirm"
Write-Host "  .\tinylm.cmd report --latest --zip"
Write-Host ""
Write-Host "Step-by-step guide: GUIA_R4_WIFI_WINDOWS.md"
Write-Host "If the board is not detected: install the CH340/CP210x driver (only for clone"
Write-Host "boards), close the Arduino IDE / serial monitor, and check the COM port in"
Write-Host "Device Manager. The Uno R4 uses native USB and needs no driver on Windows 10+."
