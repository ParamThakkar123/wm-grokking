# Score the E1 CPU runs once their queue finishes: shared swap sets, then the axis table.
#   pwsh -File scripts/e1_score.ps1 [-WaitPid <runq pid>]
# Run from the repository root (data/, runs/, logs/ as in the main checkout).
param([int]$WaitPid = 0)
$ErrorActionPreference = "Stop"
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
$env:OMP_NUM_THREADS = "12"; $env:MKL_NUM_THREADS = "12"; $env:PYTHONPATH = "."
$py = "C:\Experimentation\wm-grokking\.venv\Scripts\python.exe"
$runs = @("runs\gate_cnn_r0.5_b1.0turn_K4_n1000_wd0.1_8k", "runs\gate_cnn_r0.997_b0.75turn_K4_n1000_wd0.1_8k")
"$(Get-Date -Format s) common_swap start"
& $py -m wm_grokking.common_swap @runs --sets data/habit/push_r0.5_b0.5 data/habit/push_r0.997_b0.5 --device cpu
if ($LASTEXITCODE) { throw "common_swap failed: $LASTEXITCODE" }
"$(Get-Date -Format s) axis_results"
& $py -m wm_grokking.axis_results --runs runs --out results/axes
"$(Get-Date -Format s) done"
