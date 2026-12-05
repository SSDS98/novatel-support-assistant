# Train LoRA, run FT on all sets, then automatic metrics. (Judge + analysis run afterwards.)
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python.exe"
& $py train_lora.py 2>$null
foreach ($set in "test", "robustness", "injection") {
  & $py infer.py --system ft --set $set 2>$null | Select-Object -Last 1
}
& $py metrics.py 2>$null
