# Build the GUI into a Windows exe (onedir).
# Usage: powershell -ExecutionPolicy Bypass -File build\build_exe.ps1
$ErrorActionPreference = "Stop"
$proj = Split-Path -Parent $PSScriptRoot
Set-Location $proj
$py = Join-Path $proj ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "==> Check ONNX models"
foreach ($m in @("models\det_best.onnx", "models\rec_best.onnx", "models\province_best.onnx")) {
    if (-not (Test-Path (Join-Path $proj $m))) {
        throw "Missing $m; run scripts\export_models.py first."
    }
}

Write-Host "==> Clean old build"
Remove-Item -Recurse -Force build\dist, build\work -ErrorAction SilentlyContinue

Write-Host "==> Run PyInstaller"
& $py -m PyInstaller build\plate_gui.spec --noconfirm --clean --distpath build\dist --workpath build\work

$exeDir = Join-Path $proj "build\dist\PlateRecognition"
$exePath = Join-Path $exeDir "PlateRecognition.exe"
if (-not (Test-Path $exePath)) {
    throw "Build failed: PlateRecognition.exe not found."
}

Write-Host "==> Zip release"
$zip = Join-Path $proj "build\PlateRecognition_win64.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$exeDir\*" -DestinationPath $zip -CompressionLevel Optimal

Write-Host ""
Write-Host "Done: $exePath"
Write-Host "Zip : $zip"
