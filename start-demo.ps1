# Twin Depot 演示一键启动：视觉工位（手机相机，底座码坐标系），它自带控制台 http://127.0.0.1:8799/。
# 双击 start-demo.bat 运行。已经在运行的不会重复启动。关掉「视觉工位」窗口就全部停止。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Test-Port($port) {
    [bool]([System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object { $_.Port -eq $port })
}

# 手机要通过 Wi-Fi 地址连电脑：跳过 Clash、虚拟机、WSL、蓝牙这些网卡，优先 WLAN。
$skip = 'Clash|VMware|vEthernet|Loopback|Bluetooth|蓝牙'
$ip = $null; $net = $null
$profiles = Get-NetConnectionProfile | Where-Object { $_.InterfaceAlias -notmatch $skip } |
    Sort-Object { if ($_.InterfaceAlias -match 'WLAN|Wi-?Fi') { 0 } else { 1 } }
foreach ($p in $profiles) {
    $a = Get-NetIPAddress -InterfaceIndex $p.InterfaceIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '169.254.*' } | Select-Object -First 1
    if ($a) { $ip = $a.IPAddress; $net = $p.Name; break }
}
if (-not $ip) {
    Write-Host '没找到可用的 Wi-Fi 地址：请先连上和手机同一个 Wi-Fi，再运行一次。' -ForegroundColor Red
    exit 1
}
Write-Host "Wi-Fi：$net  电脑地址：$ip"

if (Test-Port 8874) {
    Write-Host '视觉工位已经在运行，不再重复启动。（换了 Wi-Fi 的话，先关掉它的窗口再运行本脚本）' -ForegroundColor Yellow
    Start-Process 'http://127.0.0.1:8799/'
} else {
    # 视觉工位自带控制台（8799），并会自动打开浏览器
    Start-Process cmd.exe -WorkingDirectory $root -ArgumentList '/k', "title 视觉工位 & .\twin.bat workcell --frame base --pipeline fast --device cuda --ip $ip"
    Write-Host '已启动视觉工位（新窗口，配对码显示在那个窗口里），控制台：http://127.0.0.1:8799/'
}

Write-Host ''
Write-Host '接下来：' -ForegroundColor Cyan
Write-Host "  1. 手机浏览器打开 http://${ip}:8842/ ，输入「视觉工位」窗口里的配对码，点「开始传输」"
Write-Host '  2. 手机别动，左右摆一下机械臂，让底座上的码轮流露出来，等页面显示「底座码已锁定」'
Write-Host '  3. 控制台网页里选「真机遥操作」，点「开始」，把主臂摆到影子姿态对齐'
