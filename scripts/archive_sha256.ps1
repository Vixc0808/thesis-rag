param(
    [string]$Root = '',
    [string]$Out = (Join-Path (Split-Path -Parent $PSScriptRoot) 'docs\experiments\archive-sha256-history.csv'),
    [string]$Label = 'current'
)

$ErrorActionPreference = 'Stop'
if (-not $Root) { throw '请用 -Root 指定要校验的目录' }
if (-not (Test-Path -LiteralPath $Root)) { throw "目录不存在: $Root" }
$Root = $Root.TrimEnd('\', '/')

$lines = Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue |
    Sort-Object FullName |
    ForEach-Object {
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
        "$hash  $($_.FullName.Substring($Root.Length + 1))"
    }
$text = $lines -join "`n"
$treeHash = [BitConverter]::ToString(
    [Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($text))
).Replace('-', '')

$row = "{0},{1},{2},{3}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Label, $treeHash, @($lines).Count
if (-not (Test-Path -LiteralPath $Out)) {
    Set-Content -LiteralPath $Out -Value 'time,label,tree_sha256,files' -Encoding UTF8
}
Add-Content -LiteralPath $Out -Value $row -Encoding UTF8

Write-Host "root     : $Root"
Write-Host "files    : $(@($lines).Count)"
Write-Host "sha256   : $treeHash"
Write-Host "history  : $Out"
