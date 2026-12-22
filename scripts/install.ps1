<#
.SYNOPSIS
  AmpereXceed (`vx`) Windows x64 Installer
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/AmpereXceed/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\AmpereXceed",
  [string]$Repo = "wjsghk7664/AmpereXceed",
  [string]$Asset = "",
  [switch]$HostOnly,
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "AmpereXceed requires 64-bit Windows (x64)."
}

$ResolvedTag = $Version
if ($Version -eq "latest") {
  try {
    $req = [System.Net.HttpWebRequest]::Create("https://github.com/$Repo/releases/latest")
    $req.Method = "HEAD"
    $req.AllowAutoRedirect = $true
    $req.UserAgent = "AmpereXceed-Installer"
    $resp = $req.GetResponse()
    try {
      $finalUri = $resp.ResponseUri.AbsoluteUri
      if ($finalUri -match '/releases/tag/([^/?#]+)$') {
        $ResolvedTag = $Matches[1]
      }
    } finally {
      $resp.Close()
    }
  } catch {
    $ResolvedTag = "latest"
  }
}

if ($ResolvedTag -eq "latest") {
  $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
  $BaseUrl = "https://github.com/$Repo/releases/download/$ResolvedTag"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vx-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"
  Write-Host "[vx] Fetching SHA256SUMS.txt ($ResolvedTag) from $Repo..."
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumPath -UseBasicParsing

  $Sums = @{}
  foreach ($line in Get-Content -Path $SumPath) {
    $trim = $line.Trim()
    if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
      $Sums[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
    }
  }

  $TargetAsset = $Asset
  if ([string]::IsNullOrWhiteSpace($TargetAsset)) {
    $SortedKeys = $Sums.Keys | Sort-Object
    if ($HostOnly) {
      $ExactHost = "amperexceed-$ResolvedTag-windows-x64-host.zip"
      if ($ResolvedTag -ne "latest" -and $Sums.ContainsKey($ExactHost)) {
        $TargetAsset = $ExactHost
      } else {
        $TargetAsset = $SortedKeys | Where-Object { $_ -like "amperexceed-*-windows-x64-host*.zip" } | Select-Object -First 1
      }
    } else {
      $ExactCuda = "amperexceed-$ResolvedTag-windows-x64-ampere-sm86.zip"
      if ($ResolvedTag -ne "latest" -and $Sums.ContainsKey($ExactCuda)) {
        $TargetAsset = $ExactCuda
      } else {
        $TargetAsset = $SortedKeys | Where-Object { $_ -like "amperexceed-*-windows-x64-ampere-*.zip" } | Select-Object -First 1
        if (-not $TargetAsset) {
          $TargetAsset = $SortedKeys | Where-Object { $_ -like "amperexceed-*-windows-x64-*.zip" } | Select-Object -First 1
        }
        if (-not $TargetAsset -and $Sums.ContainsKey("vx-win64-cuda.exe")) {
          $TargetAsset = "vx-win64-cuda.exe"
        }
      }
    }
  }

  if ([string]::IsNullOrWhiteSpace($TargetAsset) -or -not $Sums.ContainsKey($TargetAsset)) {
    throw "Could not find matching Windows x64 asset ($TargetAsset) in SHA256SUMS.txt for $Repo ($ResolvedTag)"
  }
  $Expected = $Sums[$TargetAsset]

  $DownloadPath = Join-Path $TmpDir $TargetAsset
  Write-Host "[vx] Downloading $TargetAsset ($ResolvedTag) from $Repo..."
  Invoke-WebRequest -Uri "$BaseUrl/$TargetAsset" -OutFile $DownloadPath -UseBasicParsing

  $Actual = (Get-FileHash -Path $DownloadPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $TargetAsset! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vx] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "vx.exe"
  if ($TargetAsset -like "*.zip") {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $DownloadPath -DestinationPath $ExtractDir -Force
    $FoundVx = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vx.exe" | Select-Object -First 1
    if (-not $FoundVx) {
      throw "Archive $TargetAsset does not contain vx.exe"
    }
    $BinDir = $FoundVx.DirectoryName
    Get-ChildItem -Path $BinDir -File | Where-Object { $_.Extension -in @(".exe", ".dll") } | ForEach-Object {
      Copy-Item -Path $_.FullName -Destination (Join-Path $InstallDir $_.Name) -Force
    }
  } else {
    Copy-Item -Path $DownloadPath -Destination $DestExe -Force
  }
  Write-Host "[vx] Installed to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $InstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$InstallDir"
      Write-Host "[vx] Added $InstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  vx probe"
  Write-Host "  vx pull --list"
  Write-Host "  vx list"
  Write-Host "  vx serve <model.gguf|model.fitq|dir>"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
