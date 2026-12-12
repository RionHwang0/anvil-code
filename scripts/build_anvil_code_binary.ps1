# Build the Windows executable (release\anvil.exe) with PyInstaller.
# Run from the repository root on a Windows machine with Python 3.10+:
#   powershell -ExecutionPolicy Bypass -File scripts\build_anvil_code_binary.ps1
# Offline: set $env:WHEELHOUSE to a folder of wheels downloaded beforehand.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { 'python' }
$venv = if ($env:VENV_DIR) { $env:VENV_DIR } else { '.venv-build' }
if (-not (Test-Path "$venv\Scripts\python.exe")) { & $python -m venv $venv }
$py = Join-Path $root "$venv\Scripts\python.exe"

if ($env:WHEELHOUSE) {
    & $py -m pip install --no-index --find-links $env:WHEELHOUSE -r requirements-build.txt
} else {
    & $py -m pip install -r requirements-build.txt
}
if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }

& $py -m PyInstaller --clean --noconfirm --distpath dist --workpath build anvil-code.spec
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }

New-Item -ItemType Directory -Force release | Out-Null
Copy-Item -Force dist\anvil.exe release\anvil.exe

& release\anvil.exe --self-check --json | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'the built executable failed its self-check' }
& release\anvil.exe --version

Write-Host "Built release\anvil.exe"
Write-Host "Put anvil.exe in a folder on PATH, and a .env file next to it with"
Write-Host "OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL. Run it in Windows Terminal."
