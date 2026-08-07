# =============================================================================
# pack_project.ps1
# Package the Camera project for transfer to Jetson Orin
# Usage: .\pack_project.ps1
# =============================================================================

$ProjectDir  = "C:\Users\Z5\Desktop\move\Camera"
$OutputName  = "camera_project"

# Output to Desktop (short ASCII path, safe for tar)
$OutputDir   = "$env:USERPROFILE\Desktop"
$OutputPath  = "$OutputDir\$OutputName.tar.gz"

# Directories/patterns to exclude from the package
$ExcludeDirs = @("venv*", "__pycache__", "runs", "jpgs", "logs", ".git", ".idea", ".fleet")

Write-Host ""
Write-Host "=============================================="
Write-Host "  Camera Project - Pack Script"
Write-Host "  Output: $OutputPath"
Write-Host "=============================================="
Write-Host ""

# Check if tar is available (built-in since Windows 10 1803)
if (-not (Get-Command tar -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] 'tar' not found. Please use Windows 10 1803 or later." -ForegroundColor Red
    exit 1
}

# Create temp staging directory under USERPROFILE (ASCII-safe path)
$TempBase = "$env:USERPROFILE\AppData\Local\Temp"
$TempDir  = "$TempBase\$OutputName"

if (Test-Path $TempDir) {
    Remove-Item -Recurse -Force $TempDir
}

Write-Host "[INFO] Copying project files..." -ForegroundColor Blue
New-Item -ItemType Directory -Path "$TempDir" | Out-Null

# Copy files into $TempDir\camera_project\ (so tar produces the right structure)
$StagingDir = "$TempDir\$OutputName"
New-Item -ItemType Directory -Path $StagingDir | Out-Null

Get-ChildItem -Path $ProjectDir | Where-Object {
    $item = $_.Name
    $skip = $false
    foreach ($pattern in $ExcludeDirs) {
        if ($item -like $pattern) { $skip = $true; break }
    }
    -not $skip
} | ForEach-Object {
    if ($_.PSIsContainer) {
        Copy-Item -Path $_.FullName -Destination "$StagingDir\$($_.Name)" -Recurse
    } else {
        Copy-Item -Path $_.FullName -Destination "$StagingDir\"
    }
}

# Show what will be packed
Write-Host "[INFO] Files staged:" -ForegroundColor Blue
Get-ChildItem -Path $StagingDir | ForEach-Object { Write-Host "       $($_.Name)" }
Write-Host ""

# Create the tar.gz archive (run from TempDir so the archive contains camera_project/)
Write-Host "[INFO] Creating archive..." -ForegroundColor Blue
$PreviousLocation = Get-Location
Set-Location $TempDir

tar -czf $OutputPath $OutputName
$TarExit = $LASTEXITCODE

Set-Location $PreviousLocation

# Verify result
if ($TarExit -eq 0 -and (Test-Path $OutputPath)) {
    $SizeMB = [math]::Round((Get-Item $OutputPath).Length / 1MB, 2)
    Write-Host "[OK]   Archive created successfully!" -ForegroundColor Green
    Write-Host "       Path : $OutputPath"
    Write-Host "       Size : $SizeMB MB"
} else {
    Write-Host "[ERROR] Packaging failed (tar exit code: $TarExit)." -ForegroundColor Red
    exit 1
}

# Cleanup temp directory
Remove-Item -Recurse -Force $TempDir
Write-Host "[INFO] Temp files cleaned up."

Write-Host ""
Write-Host "=============================================="
Write-Host "  Transfer to Jetson:"
Write-Host ""
Write-Host "  Option 1 - SCP (same network):"
Write-Host "    scp $OutputPath user@<jetson-ip>:~/"
Write-Host ""
Write-Host "  Option 2 - USB drive:"
Write-Host "    Copy camera_project.tar.gz to USB, then on Jetson:"
Write-Host "    cp /media/<user>/<USB>/camera_project.tar.gz ~/"
Write-Host ""
Write-Host "  On Jetson, extract and setup:"
Write-Host "    tar -xzf ~/camera_project.tar.gz -C ~/"
Write-Host "    cd ~/camera_project"
Write-Host "    bash setup_jetson.sh"
Write-Host "=============================================="
Write-Host ""
