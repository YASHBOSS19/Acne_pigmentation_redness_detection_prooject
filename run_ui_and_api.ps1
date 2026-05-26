param(
    [string]$UiPath = "E:\skin (2)\skin\skin",
    [string]$UiBuildDirName = "dist",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

Write-Host "Building UI..."
Push-Location $UiPath
npm run build
Pop-Location

$buildPath = Join-Path $UiPath $UiBuildDirName
$env:UI_BUILD_DIR = $buildPath

Write-Host "Starting API with UI_BUILD_DIR=$buildPath"
D:\Ensemble\.venv\Scripts\python.exe -m uvicorn api:app --host 0.0.0.0 --port $Port
