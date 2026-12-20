param(
    [ValidateRange(1,65535)][int]$Port = 8765,
    [string]$ResultsRoot,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$url = "http://127.0.0.1:$Port/"
$existing = $null
try {
    $existing = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 2
} catch {
    # A new local listener will be started below.
}
if ($existing -and $existing.Content -match '<title>CAD2BIM') {
    if ($ResultsRoot) { throw "端口 $Port 已运行工作台。要额外挂载目录，请用 -Port 选择另一个端口。" }
    Write-Host "工作台已在运行，正在打开浏览器: $url"
    if (-not $NoBrowser) { Start-Process -FilePath $url }
    return
}
$server = Join-Path $repoRoot 'CAD2BIM_Start\workbench\server.py'
if (-not (Test-Path -LiteralPath $server)) {
    throw "未找到工作台入口文件: $server"
}
Write-Host "正在启动 CAD2BIM 3D 工作台: $url"
Write-Host "提示：请保留此窗口以维持服务运行；按 Ctrl+C 或关闭窗口即可停止服务。"
$params = @('-X', 'utf8', '-u', $server, '--port', $Port)
if ($ResultsRoot) { $params += @('--results-root', $ResultsRoot) }
if (-not $NoBrowser) { $params += '--open' }
& python @params
if ($LASTEXITCODE -ne 0) { throw "工作台未正常退出，请查看上方提示。若端口已占用，可加 -Port 8766" }
