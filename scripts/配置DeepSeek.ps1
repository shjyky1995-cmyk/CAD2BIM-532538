# Windows PowerShell 5.1 / PowerShell 7
$ErrorActionPreference = 'Stop'
$secret = Read-Host '请输入 DeepSeek API Key（隐藏输入，不写入项目文件）' -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try {
    $value = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr).Trim()
    if ($value.Length -lt 10 -or $value -match '\s') { throw '密钥为空、过短或含空格。未更改配置。' }
    [Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $value, 'User')
    [Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $value, 'Process')
    Write-Host '已保存到当前 Windows 用户环境变量。未验证密钥有效性，未联网。'
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    $secret.Dispose()
    Remove-Variable -Name value -ErrorAction SilentlyContinue
}

