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

$Headers = @{ "User-Agent" = "AmpereXceed-Installer" }

function Parse-Sha256Text([string]$Text, [string]$AssetName) {
  foreach ($rawLine in ($Text -split "`r?`n")) {
    $line = $rawLine.Trim()
    if (-not $line) { continue }
    if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
      $h = $Matches[1].ToLowerInvariant()
      $n = $Matches[2].Trim()
      if ([string]::IsNullOrWhiteSpace($AssetName) -or $n -eq $AssetName) {
        return $h
      }
    } elseif ($line -match '^([0-9a-fA-F]{64})$') {
      return $Matches[1].ToLowerInvariant()
    }
  }
  return $null
}

$ResolvedTag = $Version
$ReleaseAssets = @()
$ApiUrl = if ($Version -eq "latest") {
  "https://api.github.com/repos/$Repo/releases/latest"
} else {
  "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

try {
  $RelJson = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers -UseBasicParsing
  if ($RelJson -and $RelJson.tag_name) {
    $ResolvedTag = [string]$RelJson.tag_name
  }
  if ($RelJson -and $RelJson.assets) {
    $ReleaseAssets = @($RelJson.assets)
  }
} catch {
  # Fallback to redirect tag probe if GitHub API is rate-limited or unreachable.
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
}

if ($ResolvedTag -eq "latest") {
  $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
  $BaseUrl = "https://github.com/$Repo/releases/download/$ResolvedTag"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vx-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  # Fetch optional combined SHA256SUMS.txt (Linux CI publishes this; Windows ZIPs may use per-asset .sha256 sidecars).
  $Sums = @{}
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"
  try {
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -Headers $Headers -OutFile $SumPath -UseBasicParsing
    foreach ($line in Get-Content -Path $SumPath) {
      $trim = $line.Trim()
      if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
        $Sums[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
      }
    }
  } catch {
    # Sidecar .sha256 will be verified below.
  }

  $AssetNames = @()
  if ($ReleaseAssets.Count -gt 0) {
    $AssetNames = @($ReleaseAssets | ForEach-Object { [string]$_.name } | Sort-Object)
  } else {
    $AssetNames = @($Sums.Keys | Sort-Object)
  }

  $TargetAsset = $Asset
  if ([string]::IsNullOrWhiteSpace($TargetAsset)) {
    if ($HostOnly) {
      $ExactHost = "amperexceed-$ResolvedTag-windows-x64-host.zip"
      if ($ResolvedTag -ne "latest" -and ($AssetNames -contains $ExactHost)) {
        $TargetAsset = $ExactHost
      } else {
        $TargetAsset = $AssetNames | Where-Object { $_ -like "amperexceed-*-windows-x64-host*.zip" } | Select-Object -First 1
      }
    } else {
      $ExactCuda = "amperexceed-$ResolvedTag-windows-x64-ampere-sm86.zip"
      if ($ResolvedTag -ne "latest" -and ($AssetNames -contains $ExactCuda)) {
        $TargetAsset = $ExactCuda
      } else {
        $TargetAsset = $AssetNames | Where-Object { $_ -like "amperexceed-*-windows-x64-ampere-*.zip" } | Select-Object -First 1
        if (-not $TargetAsset) {
          $TargetAsset = $AssetNames | Where-Object { $_ -like "amperexceed-*-windows-x64-*.zip" } | Select-Object -First 1
        }
        if (-not $TargetAsset -and ($AssetNames -contains "vx-win64-cuda.exe")) {
          $TargetAsset = "vx-win64-cuda.exe"
        }
        if (-not $TargetAsset -and $ReleaseAssets.Count -eq 0 -and $ResolvedTag -ne "latest") {
          $TargetAsset = $ExactCuda
        }
      }
    }
  }

  if ([string]::IsNullOrWhiteSpace($TargetAsset)) {
    throw "Could not find a matching Windows x64 release asset for $Repo ($ResolvedTag). Pass -Asset <filename> to specify one explicitly."
  }

  # Resolve expected SHA-256 from SHA256SUMS.txt OR per-asset .sha256 sidecar (`<stem>.sha256` / `<asset>.sha256`).
  $Expected = $null
  if ($Sums.ContainsKey($TargetAsset)) {
    $Expected = $Sums[$TargetAsset]
  } else {
    $Stem = [System.IO.Path]::GetFileNameWithoutExtension($TargetAsset)
    $SidecarCands = @("$Stem.sha256", "$TargetAsset.sha256")
    foreach ($sc in $SidecarCands) {
      $ScUrl = "$BaseUrl/$sc"
      $MatchedObj = $ReleaseAssets | Where-Object { [string]$_.name -eq $sc } | Select-Object -First 1
      if ($MatchedObj -and $MatchedObj.browser_download_url) {
        $ScUrl = [string]$MatchedObj.browser_download_url
      }
      try {
        Write-Host "[vx] Fetching checksum sidecar $sc ($ResolvedTag) from $Repo..."
        $ScPath = Join-Path $TmpDir $sc
        Invoke-WebRequest -Uri $ScUrl -Headers $Headers -OutFile $ScPath -UseBasicParsing
        $Parsed = Parse-Sha256Text (Get-Content -Path $ScPath -Raw) $TargetAsset
        if ($Parsed) {
          $Expected = $Parsed
          break
        }
      } catch {
        # Try next candidate.
      }
    }
  }

  if ([string]::IsNullOrWhiteSpace($Expected)) {
    throw "Could not find a SHA-256 checksum for $TargetAsset in SHA256SUMS.txt or per-asset .sha256 sidecar for $Repo ($ResolvedTag)."
  }

  $DownloadUrl = "$BaseUrl/$TargetAsset"
  $MatchedAssetObj = $ReleaseAssets | Where-Object { [string]$_.name -eq $TargetAsset } | Select-Object -First 1
  if ($MatchedAssetObj -and $MatchedAssetObj.browser_download_url) {
    $DownloadUrl = [string]$MatchedAssetObj.browser_download_url
  }

  $DownloadPath = Join-Path $TmpDir $TargetAsset
  Write-Host "[vx] Downloading $TargetAsset ($ResolvedTag) from $Repo..."
  Invoke-WebRequest -Uri $DownloadUrl -Headers $Headers -OutFile $DownloadPath -UseBasicParsing

  $Actual = (Get-FileHash -Path $DownloadPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $TargetAsset! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vx] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  # Preserve full CMake install layout (`<InstallDir>\bin\` + `<InstallDir>\share\amperexceed\...`)
  # so `vx pull --list`, `vx fetch-mtp`, and popularity assets work immediately from any directory.
  $BinInstallDir = Join-Path $InstallDir "bin"
  New-Item -ItemType Directory -Path $BinInstallDir -Force | Out-Null
  $DestExe = Join-Path $BinInstallDir "vx.exe"
  if ($TargetAsset -like "*.zip") {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $DownloadPath -DestinationPath $ExtractDir -Force
    $FoundVx = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vx.exe" | Select-Object -First 1
    if (-not $FoundVx) {
      throw "Archive $TargetAsset does not contain vx.exe"
    }
    $ExtractedBinDir = $FoundVx.DirectoryName
    Get-ChildItem -Path $ExtractedBinDir -File | Where-Object { $_.Extension -in @(".exe", ".dll") } | ForEach-Object {
      Copy-Item -Path $_.FullName -Destination (Join-Path $BinInstallDir $_.Name) -Force
    }
    $PkgRoot = Split-Path -Path $ExtractedBinDir -Parent
    $ExtractedShare = Join-Path $PkgRoot "share"
    if (Test-Path $ExtractedShare) {
      $DestShare = Join-Path $InstallDir "share"
      New-Item -ItemType Directory -Path $DestShare -Force | Out-Null
      Copy-Item -Path (Join-Path $ExtractedShare "*") -Destination $DestShare -Recurse -Force
    }
    $WinReadme = Join-Path $PkgRoot "README-Windows.txt"
    if (Test-Path $WinReadme) {
      Copy-Item -Path $WinReadme -Destination (Join-Path $InstallDir "README-Windows.txt") -Force
    }
  } else {
    Copy-Item -Path $DownloadPath -Destination $DestExe -Force
  }
  Write-Host "[vx] Installed to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $BinInstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$BinInstallDir" } else { $BinInstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$BinInstallDir"
      Write-Host "[vx] Added $BinInstallDir to User PATH (restart terminal if needed)."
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
