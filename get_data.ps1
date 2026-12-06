# Downloads the prepared data (output of steps 0-3) from the GitHub release and unpacks it into data\
# so steps 4-10 can be done without downloading and converting the raw datasets (37 GB).
#
# Run from the repository folder in PowerShell:
#     powershell -ExecutionPolicy Bypass -File .\get_data.ps1
# Without the openSMILE features (only needed for the step-7 baseline, saves 0.6 GB):
#     powershell -ExecutionPolicy Bypass -File .\get_data.ps1 -NoBaseline
#
# Safe to run again: finished files are skipped, interrupted downloads continue where they stopped.

param([switch]$NoBaseline)

$ErrorActionPreference = "Stop"
$URL = "https://github.com/ash-naj/music-mood-recognition/releases/download/data-v1"
$FILES = @("core.zip", "fma_spectrograms_1.zip", "fma_spectrograms_2.zip", "fma_spectrograms_3.zip",
           "fma_spectrograms_4.zip", "fma_spectrograms_5.zip")
if (-not $NoBaseline) { $FILES += "deam_features.zip" }

Set-Location $PSScriptRoot                         # the zips contain paths like data\aligned\2.npz
$DOWNLOADS = "data\_downloads"
New-Item -ItemType Directory -Force $DOWNLOADS | Out-Null

# the list of correct checksums, to detect broken downloads
curl.exe -L --fail -s -o "$DOWNLOADS\SHA256SUMS.txt" "$URL/SHA256SUMS.txt"
if ($LASTEXITCODE -ne 0) { throw "Could not reach GitHub. Check the internet connection and run again." }
$expected = @{}
foreach ($line in Get-Content "$DOWNLOADS\SHA256SUMS.txt") {
    $hash, $name = $line -split "\s+"
    $expected[$name] = $hash
}

foreach ($file in $FILES) {
    $zip = "$DOWNLOADS\$file"
    $done = "$DOWNLOADS\$file.done"
    if (Test-Path $done) { Write-Host "already done: $file"; continue }

    Write-Host "downloading $file ..."
    curl.exe -L --fail -C - -o $zip "$URL/$file"   # -C - = continue an interrupted download
    if ($LASTEXITCODE -ne 0) {                     # connection lost: keep the part we have, resume next time
        throw "Download of $file was interrupted. Run the script again to continue it."
    }

    Write-Host "checking $file ..."
    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $expected[$file]) {
        Remove-Item $zip
        throw "$file is damaged and was deleted. Run the script again to download it again."
    }

    Write-Host "unpacking $file ..."
    tar.exe -xf $zip                               # tar.exe (built into Windows 10/11) also unpacks .zip
    if ($LASTEXITCODE -ne 0) { Expand-Archive -Path $zip -DestinationPath . -Force }

    Remove-Item $zip                               # free the space, the unpacked files stay
    New-Item -ItemType File $done | Out-Null
}

# final check: does every folder have the number of files it should have?
$CHECKS = [ordered]@{
    "data\aligned"           = 1802     # one .npz per DEAM song
    "data\labels"            = 2        # dynamic_labels.csv, song_labels.csv
    "data\spectrograms\fma"  = 24980    # one .npy per FMA clip
    "data\deam\annotations"  = 3610     # raw DEAM annotation CSVs (averaged and per rater)
}
if (-not $NoBaseline) { $CHECKS["data\deam\features"] = 1802 }   # one openSMILE .csv per DEAM song

$all_ok = $true
foreach ($folder in $CHECKS.Keys) {
    $found = 0
    if (Test-Path $folder) { $found = (Get-ChildItem $folder -Recurse -File).Count }
    if ($found -eq $CHECKS[$folder]) { Write-Host "OK       $folder  ($found files)" }
    else { Write-Host "MISSING  $folder  ($found of $($CHECKS[$folder]) files)"; $all_ok = $false }
}
foreach ($file in @("data\fma\fma_metadata\tracks.csv", "data\fma\fma_metadata\genres.csv", "data\spectrograms\fma_failed.txt")) {
    if (Test-Path $file) { Write-Host "OK       $file" } else { Write-Host "MISSING  $file"; $all_ok = $false }
}
if ($all_ok) { Write-Host "`nAll data is in place. Continue with step 4 in README.md." }
else {
    Write-Host "`nSomething is missing. Only that part needs to be downloaded again:"
    Write-Host "  data\spectrograms\fma missing -> delete data\_downloads\fma_spectrograms_*.done"
    Write-Host "  data\deam\features missing    -> delete data\_downloads\deam_features.zip.done"
    Write-Host "  anything else missing        -> delete data\_downloads\core.zip.done"
    Write-Host "then run the script again (it skips every zip that still has its .done file)."
}
