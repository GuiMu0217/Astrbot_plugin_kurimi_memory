# 把本地记忆库目录共享给局域网里跑机器人的那台机器
#
# 在「记忆库所在的这台机器」上用管理员 PowerShell 运行：
#     .\tools\setup-share.ps1 -SourcePath <记忆库目录>          # 只给当前账号
#     .\tools\setup-share.ps1 -Account "yy\botuser"            # 指定账号
#     .\tools\setup-share.ps1 -Account "yy\botuser" -Remove    # 撤销共享
#
# 跑完会打印一条在机器人那台机器上要执行的 net use 命令。

param(
    [string]$ShareName = "人格",
    [string]$SourcePath = "",
    [string]$Account = "",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "需要管理员权限运行。"
    exit 1
}

if ($Remove) {
    if (Get-SmbShare -Name $ShareName -ErrorAction SilentlyContinue) {
        Remove-SmbShare -Name $ShareName -Force
        Write-Host "已删除共享：$ShareName"
    } else {
        Write-Host "没有找到共享：$ShareName"
    }
    exit 0
}

if (-not $SourcePath -or -not (Test-Path $SourcePath)) {
    Write-Error "请用 -SourcePath 指定存在的记忆库目录：$SourcePath"
    exit 1
}

if (-not $Account) {
    $Account = "$env:USERDOMAIN\$env:USERNAME"
    Write-Host "未指定 -Account，默认只给当前账号：$Account"
}

$existing = Get-SmbShare -Name $ShareName -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.Path -ne $SourcePath) {
        Write-Error "已经有同名共享但路径不同：$($existing.Path)。先改名或删除。"
        exit 1
    }
    Write-Host "共享已存在，补齐权限。"
} else {
    New-SmbShare -Name $ShareName -Path $SourcePath -FullAccess $Account | Out-Null
    Write-Host "已创建共享：$ShareName -> $SourcePath（完全控制：$Account）"
}

Grant-SmbShareAccess -Name $ShareName -AccountName $Account -AccessRight Full -Force | Out-Null

$ip = (Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254*" } |
        Select-Object -First 1).IPAddress

Write-Host ""
Write-Host "在跑 AstrBot 的那台机器上执行（把 <密码> 换成对应账号密码）："
Write-Host "    net use \\$ip\$ShareName /user:$Account <密码> /persistent:yes"
Write-Host ""
Write-Host "然后插件配置里填："
Write-Host "    memory_dir = \\$ip\$ShareName"
