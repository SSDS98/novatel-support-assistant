$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python.exe"
foreach ($s in "b0", "b1") {
  foreach ($set in "test", "robustness", "injection") {
    & $py infer.py --system $s --set $set 2>$null | Select-Object -Last 1
  }
}
