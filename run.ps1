# One-command runner (Windows PowerShell).  Usage:  .\run.ps1 <task>
#
#   setup      create .venv (Python 3.12) and install requirements.txt
#   test       pytest (includes the no-leakage tests; tests that need the downloaded data skip themselves)
#   lint       ruff
#   app        start the Streamlit app (needs the 2026 data and models/sep2026 once)
#
#   quick22    May 2022 data: clean, parser audit, evaluation, duplicate sensitivity (about 4 minutes)
#   quick26    Sep 2026 data: clean, evaluation (about 2 minutes)
#   models22   nested Optuna tuning on the 2022 data (about 45 minutes)
#   models26   nested Optuna tuning on the 2026 data (about 25 minutes)
#   final22    tune and fit the deployable 2022 model     final26   same for the 2026 model (the one the app serves)
#   explain22  SHAP and permutation importance (2022)     explain26 same for 2026
#   drift      2022 vs 2026 market shift (needs final22)
#   sanity     behaviour checks of the deployed model (mileage and year logic) -> reports/sep2026/sanity_checks.json
#   robust     crash test over every offered make and model, and latency -> reports/sep2026/robustness.json
#   check      score the model on your hand-collected listings: data/manual_check.csv (see data/README.md)
#   full       everything above in the right order (about 90 minutes)
#
# Data files are third-party and not in the repository: see data/README.md.
param([Parameter(Position = 0)][string]$Task = "quick26")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$cfg26 = "config/config_2026.yaml"

function Need-Venv { if (-not (Test-Path $py)) { throw "No .venv found. Run: .\run.ps1 setup" } }
function Step([string]$cmd, [string]$cfg = "") {
    Need-Venv
    if ($cfg) { & $py -m carprice $cmd --config $cfg } else { & $py -m carprice $cmd }
    if ($LASTEXITCODE -ne 0) { throw "carprice $cmd failed" }
}

switch ($Task) {
    "setup" {
        if (-not (Test-Path $py)) { py -3.12 -m venv .venv }
        & $py -m pip install --upgrade pip
        & $py -m pip install -r requirements.txt
    }
    "test"      { Need-Venv; & $py -m pytest }
    "lint"      { Need-Venv; & $py -m ruff check carprice tests app }
    "app"       { Need-Venv; & $py -m streamlit run app/main.py }
    "quick22"   { Step clean; Step audit; Step evaluate; Step sensitivity }
    "quick26"   { Step clean $cfg26; Step evaluate $cfg26 }
    "models22"  { Step models }
    "models26"  { Step models $cfg26 }
    "final22"   { Step final }
    "final26"   { Step final $cfg26 }
    "explain22" { Step explain }
    "explain26" { Step explain $cfg26 }
    "drift"     { Step drift }
    "check"     { Step check $cfg26 }
    "sanity"    { Step sanity }
    "robust"    { Step robust }
    "full" {
        Step clean; Step audit; Step evaluate; Step sensitivity; Step models; Step final; Step explain
        Step clean $cfg26; Step evaluate $cfg26; Step models $cfg26; Step final $cfg26; Step explain $cfg26
        Step drift; Step sanity; Step robust
    }
    default { throw "Unknown task '$Task'. See the header of run.ps1." }
}
