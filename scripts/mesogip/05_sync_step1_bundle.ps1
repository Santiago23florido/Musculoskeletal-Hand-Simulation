<#
.SYNOPSIS
    Export compact pre-labelled Step-1 sidecars locally and sync ONLY the exact 460 P2
    sub-01..04 event .npz files + frozen P2 setrec24 checkpoints to Mesogip.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/mesogip/05_sync_step1_bundle.ps1
#>
param(
    [string]$HostAlias = "mesogip",
    [string]$RemoteRepo = "~/proyectos/Musculoskeletal-Hand-Simulation"
)

$ErrorActionPreference = "Stop"
$env:PARETO_MC_OUTPUT = "outputs/pareto_mc/development_v2"

Write-Host "[1/3] Exporting compact lossless label + posture sidecars locally..." -ForegroundColor Cyan
.\.venv-benchmarks\Scripts\python.exe -m benchmarks.pareto_mc.embc_velocity export-labels

Write-Host "[2/3] Syncing compact sidecars and frozen P2 setrec24 reference checkpoints..." -ForegroundColor Cyan
ssh -o BatchMode=yes $HostAlias "mkdir -p $RemoteRepo/outputs/pareto_mc/development_v2/EMBC_step1_velocity $RemoteRepo/outputs/pareto_mc/development_v2/P2_context_c4"

cmd /c "tar -czf - outputs/pareto_mc/development_v2/EMBC_step1_velocity/bundle_manifest.json outputs/pareto_mc/development_v2/EMBC_step1_velocity/labels outputs/pareto_mc/development_v2/P2_context_c4/setrec24 | ssh -o BatchMode=yes $HostAlias ""tar -xzf - -C $RemoteRepo"""

Write-Host "[3/3] Checking and streaming missing P2 event .npz archives (no re-compression)..." -ForegroundColor Cyan
$manifest = Get-Content "outputs/pareto_mc/development_v2/EMBC_step1_velocity/bundle_manifest.json" | ConvertFrom-Json
$allRel = @()
foreach ($prop in $manifest.entries.PSObject.Properties) {
    $allRel += "outputs/pareto_mc/development_v2/$($prop.Value.events_rel)"
}
$allRel = $allRel | Sort-Object -Unique

# Group by parent directory for clean, resumable streaming
$groups = $allRel | Group-Object { Split-Path $_ -Parent }
$tmpList = [System.IO.Path]::GetTempFileName()
try {
    foreach ($g in $groups) {
        $dir = $g.Name -replace '\\', '/'
        $expected = $g.Count
        $remoteCount = [int](ssh -o BatchMode=yes $HostAlias "find $RemoteRepo/$dir -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l")
        if ($remoteCount -ge $expected) {
            Write-Host "  [skip] $dir ($remoteCount/$expected already on Mesogip)" -ForegroundColor DarkGray
            continue
        }
        Write-Host "  [sync] $dir ($expected files)..." -ForegroundColor Green
        ($g.Group | ForEach-Object { $_ -replace '\\', '/' }) | Set-Content -Encoding Ascii $tmpList
        cmd /c "tar -cf - -T ""$tmpList"" | ssh -o BatchMode=yes $HostAlias ""tar -xf - -C $RemoteRepo"""
    }
} finally {
    Remove-Item -Force $tmpList -ErrorAction SilentlyContinue
}

Write-Host "Step 1 bundle sync complete! Submit with: sbatch scripts/mesogip/06_phase3_step1_velocity.sbatch" -ForegroundColor Cyan
