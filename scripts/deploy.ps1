<#
.SYNOPSIS
    Deploys TruckCFD Studio from this local Windows repo to cfd-compute (192.168.5.12) and restarts the service.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RemoteHost = "cfd-compute"
$RemoteAppDir = "/opt/cfd-studio"

Write-Host "Deploying TruckCFD Studio from $RepoRoot -> ${RemoteHost}:${RemoteAppDir} ..." -ForegroundColor Cyan

# Ensure target folders exist
ssh $RemoteHost "mkdir -p $RemoteAppDir/cfd_studio $RemoteAppDir/web $RemoteAppDir/scripts $RemoteAppDir/deploy"

# Copy application files cleanly via scp
scp -r "$RepoRoot\cfd_studio\*" "${RemoteHost}:${RemoteAppDir}/cfd_studio/"
scp -r "$RepoRoot\web\*" "${RemoteHost}:${RemoteAppDir}/web/"
scp "$RepoRoot\scripts\generate_demo_truck.py" "${RemoteHost}:${RemoteAppDir}/scripts/"
scp "$RepoRoot\deploy\cfd-studio.service" "${RemoteHost}:/etc/systemd/system/cfd-studio.service"
scp "$RepoRoot\requirements.txt" "${RemoteHost}:${RemoteAppDir}/requirements.txt"

ssh $RemoteHost "sed -i 's/\r$//' /etc/systemd/system/cfd-studio.service && systemctl daemon-reload && systemctl enable --now cfd-studio && systemctl restart cfd-studio && sleep 2 && systemctl --no-pager status cfd-studio | head -n 15"

Write-Host "`nDeployed! Web Studio URL: http://192.168.5.12:8080" -ForegroundColor Green
