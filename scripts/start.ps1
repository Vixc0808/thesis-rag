param(
    [switch]$Api,
    [switch]$Ui,
    [switch]$All,
    [string]$LogLevel = 'INFO',
    [switch]$Online,
    [switch]$Reload,
    [int]$Port = 8000,
    [int]$UiPort = 8501
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = $env:KB_PYTHON
if ($python -and -not (Test-Path -LiteralPath $python)) {
    Write-Warning "KB_PYTHON 指向的路径不存在：$python，回退到默认解释器"
    $python = $null
}
if (-not $python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $python = $cmd.Source
    }
    else {
        throw '未找到 Python：请设置 KB_PYTHON 指向 python.exe，或把 python 加入 PATH'
    }
}
$env:KB_LOG_LEVEL = $LogLevel
if (-not $Online) { $env:HF_HUB_OFFLINE = '1' }
$env:KB_API_URL = "http://127.0.0.1:$Port"

Push-Location $root
try {
    if ($All) {
        $runArguments = @((Join-Path $root 'scripts\run_all.py'), '--port', "$Port", '--ui-port', "$UiPort")
        if ($Online) { $runArguments += '--online' }
        if ($Reload) { $runArguments += '--reload' }
        & $python @runArguments
        exit $LASTEXITCODE
    }

    if ($Api) {
        $arguments = @('-m', 'uvicorn', 'app.api.main:app', '--host', '127.0.0.1', '--port', "$Port")
        if ($Reload) { $arguments += '--reload' }
        & $python @arguments
    }
    elseif ($Ui) {
        & $python -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1 `
            --server.port $UiPort --server.headless=true --browser.gatherUsageStats=false
    }
    else {
        Write-Host '用法: .\scripts\start.ps1 -All 或 -Api / -Ui'
        Write-Host '参数: -Port 8000 -UiPort 8501 -Online -Reload -LogLevel INFO'
    }
}
finally {
    Pop-Location
}
