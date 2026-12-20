$result = -not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')) -or -not [string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)
if ($result) { Write-Host '已配置（不显示密钥，未联网验证）。' } else { Write-Host '尚未配置。请先运行同目录下的配置脚本。' }


