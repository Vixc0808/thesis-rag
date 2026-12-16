param(
    [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'dist')
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$stage = Join-Path $env:TEMP "thesis-rag-pack-$stamp"

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
$excludeDirs = @(
    (Join-Path $root '.git'),
    (Join-Path $root 'data\chroma'),
    (Join-Path $root 'data\uploads'),
    (Join-Path $root 'data\eval_results'),
    (Join-Path $root 'dist'),
    (Join-Path $root '.pytest_cache'),
    (Join-Path $root '.venv')
)
$excludeFiles = @(
    (Join-Path $root '.env'),
    (Join-Path $root '.streamlit\secrets.toml')
)

robocopy $root $stage /E /NFL /NDL /NJH /NJS /XD $excludeDirs /XF $excludeFiles | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy 失败，退出码 $LASTEXITCODE" }

foreach ($relative in @('data\eval_results', 'data\chroma', 'data\uploads', '.git', 'dist', '.pytest_cache', '.venv')) {
    $target = Join-Path $stage $relative
    if (Test-Path $target) { Remove-Item $target -Recurse -Force }
}
$secret = Join-Path $stage '.streamlit\secrets.toml'
if (Test-Path $secret) { Remove-Item $secret -Force }
Get-ChildItem $stage -Recurse -File -Include '*.log', '*.err', '*.pyc' -ErrorAction SilentlyContinue |
    Remove-Item -Force
Get-ChildItem $stage -Recurse -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force

if (Test-Path (Join-Path $stage 'data\eval_results')) { throw '打包残留 data/eval_results' }
if (Test-Path (Join-Path $stage '.env')) { throw '打包残留 .env' }
if (Test-Path (Join-Path $stage '.streamlit\secrets.toml')) { throw '打包残留 .streamlit/secrets.toml' }
if (-not (Test-Path (Join-Path $stage '.streamlit\config.toml'))) { throw '打包缺少 .streamlit/config.toml' }

$zip = Join-Path $OutDir "thesis-rag-$stamp.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -Force
Remove-Item $stage -Recurse -Force

$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
$sums = Join-Path $OutDir 'SHA256SUMS.txt'
"$hash  $(Split-Path $zip -Leaf)" | Set-Content -LiteralPath $sums -Encoding ASCII

Write-Host "zip      : $zip"
Write-Host "sha256   : $hash"
Write-Host "checksum : $sums"
