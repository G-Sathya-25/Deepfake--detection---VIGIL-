$ErrorActionPreference = "Continue"

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "         STARTING VIGIL CLOUDFLARE TUNNEL          " -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Connecting to Cloudflare network (takes 5-10 seconds)..." -ForegroundColor Yellow

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $scriptDir) { $scriptDir = (Get-Location).Path }

$cloudflaredPath = Join-Path $scriptDir "cloudflared.exe"
$logFile = Join-Path $scriptDir "tunnel.log"
$urlFile = Join-Path $scriptDir "PUBLIC_URL.txt"

if (-not (Test-Path $cloudflaredPath)) {
    Write-Host "[ERROR] cloudflared.exe not found at $cloudflaredPath" -ForegroundColor Red
    pause
    exit 1
}

if (Test-Path $logFile) {
    Remove-Item -Force $logFile -ErrorAction SilentlyContinue
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $cloudflaredPath
$psi.Arguments = "tunnel --url http://127.0.0.1:5000 --logfile `"$logFile`""
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true

$proc = [System.Diagnostics.Process]::Start($psi)

$foundUrl = $null
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $logFile) {
        $content = Get-Content -Path $logFile -Raw -ErrorAction SilentlyContinue
        if ($content -match '(https://[a-zA-Z0-9-]+\.trycloudflare\.com)') {
            $foundUrl = $matches[1]
            break
        }
    }
}

if ($foundUrl) {
    Set-Content -Path $urlFile -Value $foundUrl -Force
    Write-Host ""
    Write-Host "================================================================" -ForegroundColor Green
    Write-Host "  SUCCESS! YOUR PUBLIC URL IS:                                  " -ForegroundColor Green
    Write-Host "  $foundUrl" -ForegroundColor White -BackgroundColor DarkGreen
    Write-Host "================================================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "-> Saved URL to PUBLIC_URL.txt (copy & open whenever you are ready)" -ForegroundColor Cyan
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "[NOTICE] If the URL didn't auto-detect, here is the log output:" -ForegroundColor Yellow
    if (Test-Path $logFile) {
        Get-Content $logFile | Select-Object -Last 20
    }
}

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host " Tunnel is ACTIVE! Keep this window open." -ForegroundColor Cyan
Write-Host " Press Ctrl+C or close this window when you want to stop." -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

$proc.WaitForExit()
