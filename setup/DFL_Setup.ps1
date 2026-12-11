<#
  DeepFaceLive + dfl_upgrade - instalator / aktualizator

  - brak Pythona 3.10-3.12  -> instaluje Python 3.11.9 z python.org (dla biezacego uzytkownika,
                               bez uprawnien administratora; sprawdza SHA-256 i podpis PSF)
  - brak DeepFaceLive       -> pobiera DeepFaceLive z GitHuba (przypieta, sprawdzona wersja)
  - brak dfl_upgrade        -> pobiera najnowsze wydanie z GitHuba
  - jest dfl_upgrade        -> aktualizuje do najnowszego wydania
  na koniec instaluje poprawki, biblioteki GPU i modele, tworzy skrot na pulpicie.

  Parametry:
    -InstallDir <folder>      gdzie jest / ma byc DeepFaceLive
    -Backend auto|nvidia|amd  domyslnie wykrywany z karty graficznej
    -Yes                      bez pytan
#>
param(
    [string]$InstallDir = '',
    [ValidateSet('auto','nvidia','amd')][string]$Backend = 'auto',
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'   # Invoke-WebRequest is very slow with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$UpgradeRepo = 'mopsyp/dfl-upgrade'
$DflRepo     = 'iperov/DeepFaceLive'
$DflCommit   = 'fc7b787bda2b8c186e142c52857458eea3a935ed'   # last DeepFaceLive commit (repo archived)
$PyVersion   = '3.11.9'
$PyUrl       = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe"
$PySha256    = '5ee42c4eee1e6b4464bb23722f90b45303f79442df63083f05322f1785f5fdde'

function Say($msg, $color = 'Gray') { Write-Host $msg -ForegroundColor $color }
function Step($msg) { Write-Host ''; Write-Host "== $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host ''; Write-Host "BLAD: $msg" -ForegroundColor Red; exit 1 }

function Is-DflFolder($dir) {
    return ($dir -and (Test-Path (Join-Path $dir 'main.py')) -and (Test-Path (Join-Path $dir 'apps\DeepFaceLive')))
}

function Download($url, $dst) {
    Say "  pobieranie $url"
    $tmp = "$dst.part"
    Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing -Headers @{ 'User-Agent' = 'dfl-upgrade-setup' }
    Move-Item -Force $tmp $dst
}

function Get-PythonVersionOk($exe, $extraArgs) {
    try {
        $out = & $exe @extraArgs -c "import sys;print('%d.%d|%s' % (sys.version_info[0], sys.version_info[1], sys.executable))" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        $ver, $path = ($out | Select-Object -Last 1).Split('|')
        if (@('3.10','3.11','3.12') -contains $ver) { return $path }
    } catch { }
    return $null
}

function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in '3.11','3.12','3.10') {
            $p = Get-PythonVersionOk 'py' @("-$v")
            if ($p) { return $p }
        }
    }
    foreach ($name in 'python','python3') {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*\WindowsApps\*') {   # skip the Microsoft Store stub
            $p = Get-PythonVersionOk $cmd.Source @()
            if ($p) { return $p }
        }
    }
    foreach ($v in '311','312','310') {
        $exe = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$v\python.exe"
        if (Test-Path $exe) { $p = Get-PythonVersionOk $exe @(); if ($p) { return $p } }
    }
    return $null
}

function Install-Python {
    $tmp = Join-Path $env:TEMP "python-$PyVersion-amd64.exe"
    Download $PyUrl $tmp
    $hash = (Get-FileHash $tmp -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $PySha256) { Remove-Item $tmp -Force; Fail "zla suma kontrolna instalatora Pythona ($hash)" }
    $sig = Get-AuthenticodeSignature $tmp
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notlike '*Python Software Foundation*') {
        Remove-Item $tmp -Force; Fail 'instalator Pythona nie ma waznego podpisu Python Software Foundation'
    }
    Say "  instalacja Python $PyVersion (dla biezacego uzytkownika) ..."
    $p = Start-Process -FilePath $tmp -Wait -PassThru -ArgumentList @(
        '/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=1', 'InstallLauncherAllUsers=0',
        'Include_test=0', 'Include_doc=0', 'Shortcuts=0', 'AssociateFiles=0')
    Remove-Item $tmp -Force -ErrorAction SilentlyContinue
    if ($p.ExitCode -ne 0) { Fail "instalator Pythona zakonczyl sie kodem $($p.ExitCode)" }
}

function Detect-Backend {
    $names = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join '; '
    Say "  karty graficzne: $names"
    if ($names -match 'NVIDIA') { return 'nvidia' }
    return 'amd'   # DirectML works on AMD, Intel and any DirectX 12 GPU
}

function Expand-Zip($zip, $dst) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $dst)
}

# ------------------------------------------------------------------ folder
Write-Host 'DeepFaceLive + dfl_upgrade - instalator' -ForegroundColor White
if (-not $InstallDir) {
    if (Is-DflFolder $PSScriptRoot) { $InstallDir = $PSScriptRoot }
    elseif (Is-DflFolder (Split-Path $PSScriptRoot -Parent)) { $InstallDir = Split-Path $PSScriptRoot -Parent }
    elseif (Is-DflFolder (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent)) { $InstallDir = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
    else { $InstallDir = Join-Path $PSScriptRoot 'DeepFaceLive' }
    if (-not $Yes) {
        $ans = Read-Host "Folder DeepFaceLive [$InstallDir] (Enter = OK, albo wpisz inny)"
        if ($ans) { $InstallDir = $ans.Trim('"') }
    }
}
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
Say "  folder: $InstallDir"

# ------------------------------------------------------------------ backend
Step 'Karta graficzna'
if ($Backend -eq 'auto') { $Backend = Detect-Backend }
Say "  backend: $Backend $(if ($Backend -eq 'nvidia') {'(CUDA)'} else {'(DirectML / DirectX 12)'})"

# ------------------------------------------------------------------ python
Step 'Python'
$Python = Find-Python
if (-not $Python) {
    Say '  nie znaleziono Pythona 3.10-3.12' Yellow
    Install-Python
    $Python = Find-Python
    if (-not $Python) { Fail 'Python zostal zainstalowany, ale nie moge go znalezc' }
}
Say "  $Python"

# ------------------------------------------------------------------ DeepFaceLive
Step 'DeepFaceLive'
if (Is-DflFolder $InstallDir) {
    Say '  juz zainstalowany'
} else {
    if ((Test-Path $InstallDir) -and (Get-ChildItem $InstallDir -Force | Select-Object -First 1)) {
        Fail "folder $InstallDir nie jest pusty i nie zawiera DeepFaceLive - wybierz inny"
    }
    $tmp = Join-Path $env:TEMP "dfl_setup_$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    try {
        $zip = Join-Path $tmp 'dfl.zip'
        Download "https://codeload.github.com/$DflRepo/zip/$DflCommit" $zip
        Say '  rozpakowywanie ...'
        Expand-Zip $zip (Join-Path $tmp 'x')
        $top = Get-ChildItem (Join-Path $tmp 'x') -Directory | Select-Object -First 1
        if (-not (Is-DflFolder $top.FullName)) { Fail 'pobrane archiwum DeepFaceLive jest niekompletne' }
        New-Item -ItemType Directory -Force (Split-Path $InstallDir -Parent) | Out-Null
        if (Test-Path $InstallDir) { Remove-Item $InstallDir -Force }   # empty folder
        Move-Item $top.FullName $InstallDir
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    Say "  zainstalowany (commit $($DflCommit.Substring(0,7)))" Green
}

# ------------------------------------------------------------------ dfl_upgrade
Step 'dfl_upgrade'
$UpDir = Join-Path $InstallDir 'dfl_upgrade'
$Manager = Join-Path $UpDir 'dfl_upgrade.py'
if (Test-Path $Manager) {
    Say "  zainstalowana wersja: $((Get-Content (Join-Path $UpDir 'VERSION') -ErrorAction SilentlyContinue) -join '')"
    & $Python $Manager update --no-install
    if ($LASTEXITCODE -ne 0) { Fail 'sprawdzenie aktualizacji nie powiodlo sie' }
} else {
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$UpgradeRepo/releases/latest" -Headers @{ 'User-Agent' = 'dfl-upgrade-setup' }
    Say "  najnowsze wydanie: $($rel.tag_name)"
    $tmp = Join-Path $env:TEMP "dfl_upgrade_$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    try {
        $zip = Join-Path $tmp 'up.zip'
        Download $rel.zipball_url $zip
        Expand-Zip $zip (Join-Path $tmp 'x')
        $top = Get-ChildItem (Join-Path $tmp 'x') -Directory | Select-Object -First 1
        if (-not (Test-Path (Join-Path $top.FullName 'dfl_upgrade.py'))) { Fail 'pobrany pakiet dfl_upgrade jest niekompletny' }
        Move-Item $top.FullName $UpDir
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Step 'Instalacja poprawek, bibliotek GPU i modeli (pierwszy raz ok. 3-4 GB, kilka minut)'
& $Python $Manager install --backend $Backend
if ($LASTEXITCODE -ne 0) { Fail 'instalacja dfl_upgrade nie powiodla sie (szczegoly powyzej)' }

Write-Host ''
Write-Host 'GOTOWE.' -ForegroundColor Green
Say "  Uruchamianie: skrot 'DeepFaceLive (upgrade)' na pulpicie albo $InstallDir\DeepFaceLive_upgrade.bat"
Say "  Aktualizacja: $UpDir\update.bat    Cofniecie poprawek: $UpDir\uninstall.bat"
