# run_revision.ps1 -- reviewer-round-1 experiments, run in order (README, section 8).
#
#   Open PowerShell in the repo folder and run:
#       powershell -ExecutionPolicy Bypass -File .\run_revision.ps1
#
# Safe to re-run after an interruption: every step skips cells already recorded
# under results\, so only the missing work is done.  Console output is also
# appended to results\revision_log.txt.
#
# If "python" on your PATH is not the interpreter with the project packages
# (for example a conda base env), pass the folder of the right one:
#       powershell -ExecutionPolicy Bypass -File .\run_revision.ps1 -PythonDir "C:\path\to\Python313"

param([string]$PythonDir = "")

Set-Location $PSScriptRoot
if ($PythonDir) { $env:PATH = "$PythonDir;$PythonDir\Scripts;$env:PATH" }
$env:PYTHONUTF8 = "1"
$log = Join-Path $PSScriptRoot "results\revision_log.txt"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null

function Invoke-Step($name, $argLine) {
    "`n===== $name   $(Get-Date -Format 'yyyy-MM-dd HH:mm') =====" | Tee-Object -FilePath $log -Append
    cmd /c "python -u $argLine 2>&1" | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`n$name FAILED (exit $LASTEXITCODE). Fix the problem and run this script again; finished cells are kept." -ForegroundColor Red
        exit 1
    }
}

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
"using python: $py" | Tee-Object -FilePath $log -Append
python -c "import torch, timm, transformers, sklearn, scipy, pandas, matplotlib"
if ($LASTEXITCODE -ne 0) {
    Write-Host "This python lacks the project packages (pip install -r requirements.txt)." -ForegroundColor Red
    Write-Host "If '(base)' shows in your prompt, run 'conda deactivate' first so the right python is used." -ForegroundColor Red
    exit 1
}
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "torch cannot see the GPU. Install the CUDA build first (README, section 8)." -ForegroundColor Red
    exit 1
}

Invoke-Step "1/6 chance baselines and budget sizes"            "chance_baselines.py"
Invoke-Step "2/6 seeds 34 and 36 for DHA-evaluated cells"      "run_experiments.py --seeds 32 34 36 --targets dhan_shomadhan --save-adapted --save-indomain"
Invoke-Step "3/6 few-shot repeated draws (MiT-B0)"             "run_fewshot_repeats.py segformer_v0 --draws 5"
Invoke-Step "4/6 feature-level analysis (MiT-B0)"              "analyze_features.py segformer_v0 --folds all"
Invoke-Step "5/6 paired statistics"                            "analyze_stats.py"
Invoke-Step "6/6 paper tables and figures"                     "make_paper_outputs.py"

"`nALL DONE   $(Get-Date -Format 'yyyy-MM-dd HH:mm')   -> tables and figures are in paper\" | Tee-Object -FilePath $log -Append
