# Downloads the DLLs that get embedded into DFLive.exe (from official NuGet packages) into app\vendor.
# Run once before `cargo build --release`.
$ErrorActionPreference = 'Stop'
$vendor = Join-Path $PSScriptRoot 'vendor'
New-Item -ItemType Directory -Force $vendor | Out-Null
$tmp = Join-Path $env:TEMP "dflive_vendor_$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force $tmp | Out-Null
$pkgs = @(
  @{ url='https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg'
     entry='runtimes/win-x64/native/onnxruntime.dll'; file='onnxruntime.dll'
     sha='e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40' },
  @{ url='https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg'
     entry='bin/x64-win/DirectML.dll'; file='DirectML.dll'
     sha='9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1' }
)
Add-Type -AssemblyName System.IO.Compression.FileSystem
try {
  foreach ($p in $pkgs) {
    $nupkg = Join-Path $tmp 'pkg.zip'
    Invoke-WebRequest -Uri $p.url -OutFile $nupkg -UseBasicParsing
    $zip = [System.IO.Compression.ZipFile]::OpenRead($nupkg)
    try {
      $e = $zip.Entries | Where-Object { $_.FullName -eq $p.entry }
      $dst = Join-Path $vendor $p.file
      [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
    } finally { $zip.Dispose() }
    $h = (Get-FileHash $dst -Algorithm SHA256).Hash.ToLower()
    if ($h -ne $p.sha) { Remove-Item $dst; throw "checksum mismatch for $($p.file)" }
    Write-Host "ok $($p.file)"
  }
} finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
