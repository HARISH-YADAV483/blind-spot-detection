$carlaDir = "D:\CARLA\Carla-1.0-Win64-Shipping"
$carlaExe = Join-Path $carlaDir "CarlaUnreal.exe"
$env:PYTHONPATH = "D:\moto_blindspot\carla_env\Lib\site-packages"

$listening = Get-NetTCPConnection -LocalPort 2000 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Get-Process CarlaUnreal* -ErrorAction SilentlyContinue | Stop-Process -Force
    Write-Host "Starting CARLA 1.0 server..." -ForegroundColor Cyan
    Start-Process -FilePath $carlaExe -ArgumentList "-quality-level=Low -windowed -ResX=640 -ResY=360" -WorkingDirectory $carlaDir

    Write-Host "Waiting for port 2000 to open..." -ForegroundColor Yellow
    while (-not (Get-NetTCPConnection -LocalPort 2000 -State Listen -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 2
    }
    Start-Sleep -Seconds 3
}

Write-Host "CARLA ready. Launching Town15 blind-spot simulation..." -ForegroundColor Green
py -3.10 D:\moto_blindspot\carla_moto_blindspot.py --town Town15 --no-buildings --pack 10 --traffic 45
