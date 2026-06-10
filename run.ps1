# =============================================================================
# One-click launcher for the Cyber Forensic & Legal Investigation Assistant.
#
# Run via the double-clickable start.bat, or directly:
#     powershell -ExecutionPolicy Bypass -File .\run.ps1
#     .\run.ps1 -Reinstall      # force-reinstall dependencies
#
# It is idempotent: venv creation, dependency install, and DB/Chroma bootstrap
# are each skipped automatically when already done.
# =============================================================================
param([switch]$Reinstall)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Write-Step($n, $msg) { Write-Host "[$n] $msg" -ForegroundColor Cyan }

function Test-PortInUse($port) {
    try { return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop) }
    catch { return $false }
}

Write-Host ''
Write-Host '=== Cyber Forensic & Legal Investigation Assistant ===' -ForegroundColor Magenta
Write-Host ''

# --- 1. Virtual environment (Python 3.11) ------------------------------------
if (-not (Test-Path $venvPy)) {
    Write-Step '1/5' 'Membuat virtual environment Python 3.11...'
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        Write-Host 'ERROR: Python launcher "py" tidak ditemukan. Install Python 3.11 dari python.org.' -ForegroundColor Red
        exit 1
    }
    & py -3.11 -m venv .venv
    if (-not (Test-Path $venvPy)) {
        Write-Host 'ERROR: Python 3.11 tidak tersedia (py -3.11 gagal). Install Python 3.11.' -ForegroundColor Red
        exit 1
    }
} else {
    Write-Step '1/5' 'Virtual environment sudah ada (skip).'
}

# --- 2. Dependencies ----------------------------------------------------------
$depsOk = $false
if (-not $Reinstall) {
    & $venvPy -c "import fastapi, streamlit, langchain, chromadb, faiss, sqlalchemy, sentence_transformers" 2>$null
    if ($LASTEXITCODE -eq 0) { $depsOk = $true }
}
if ($depsOk) {
    Write-Step '2/5' 'Dependencies sudah terpasang (skip).'
} else {
    Write-Step '2/5' 'Menginstall dependencies (sekali jalan, bisa beberapa menit)...'
    & $venvPy -m pip install --upgrade pip | Out-Null
    & $venvPy -m pip install -r backend\requirements.txt -r frontend\requirements.txt
}

# --- 3. Environment file ------------------------------------------------------
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host '[!] File .env baru dibuat. Membuka untuk diisi GOOGLE_API_KEY...' -ForegroundColor Yellow
    Start-Process notepad.exe (Join-Path $PSScriptRoot '.env')
}
if ((Get-Content .env -Raw) -match 'your-google-gemini-api-key-here') {
    Write-Host '[!] GOOGLE_API_KEY di .env masih placeholder.' -ForegroundColor Yellow
    Write-Host '    Chat LLM akan error sampai key asli diisi (lalu jalankan launcher lagi).' -ForegroundColor Yellow
}

# --- 4. Bootstrap (seed DB + ingest docs; idempotent) ------------------------
Write-Step '3/5' 'Menyiapkan database & dokumen (idempotent)...'
Push-Location backend
& $venvPy -m scripts.bootstrap
Pop-Location

# --- 5. Launch backend + frontend in separate windows ------------------------
if (Test-PortInUse 8000) {
    Write-Step '4/5' 'Backend sudah berjalan di port 8000 (skip).'
} else {
    Write-Step '4/5' 'Menjalankan backend (port 8000) di window baru...'
    $backendCmd = "& '$venvPy' -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000"
    Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList '-NoExit', '-Command', $backendCmd

    Write-Host '    Menunggu backend siap...' -NoNewline
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Seconds 1; Write-Host '.' -NoNewline }
    }
    Write-Host ''
    if ($ready) { Write-Host '    Backend siap.' -ForegroundColor Green }
    else { Write-Host '    Backend belum merespons - cek window backend untuk error.' -ForegroundColor Yellow }
}

if (Test-PortInUse 8501) {
    Write-Step '5/5' 'Frontend sudah berjalan di port 8501 (skip).'
} else {
    Write-Step '5/5' 'Menjalankan frontend (port 8501) di window baru...'
    $frontendCmd = "`$env:BACKEND_URL='http://127.0.0.1:8000'; `$env:API_PREFIX='/api/v1'; & '$venvPy' -m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1"
    Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList '-NoExit', '-Command', $frontendCmd
}

Start-Sleep -Seconds 4
Start-Process 'http://localhost:8501'

Write-Host ''
Write-Host '======================================================================' -ForegroundColor Green
Write-Host '  Selesai!' -ForegroundColor Green
Write-Host '  UI       : http://localhost:8501'
Write-Host '  API docs : http://localhost:8000/docs'
Write-Host ''
Write-Host '  Backend & frontend berjalan di DUA window terpisah.'
Write-Host '  Untuk menghentikan: tutup kedua window itu, atau jalankan stop.bat'
Write-Host '======================================================================' -ForegroundColor Green
