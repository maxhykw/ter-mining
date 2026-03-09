# ========================================
# 完整验证流程 — 对所有 4 种 prompt 模式运行 Step 1+2+3
# ========================================
# 使用方法:
#   .\run_complete_validation.ps1                     # 默认验证所有 FIM 模式
#   .\run_complete_validation.ps1 -Type huim          # 验证所有 HUIM 模式
#   .\run_complete_validation.ps1 -Modes minimal      # 只验证 minimal
# ========================================

param(
    [ValidateSet("fim","huim")]
    [string]$Type = "fim",

    [string[]]$Modes = @("minimal","narrative","fewshot","iterative")
)

$ErrorActionPreference = "Stop"
Set-Location -Path "C:\Users\diaod\Desktop\project-ter\generator"

Write-Host "=== TER 完整验证 ($Type) ===" -ForegroundColor Cyan
Write-Host "Modes: $($Modes -join ', ')" -ForegroundColor Cyan
Write-Host ""

$total = $Modes.Count
$idx = 0

foreach ($mode in $Modes) {
    $idx++
    $config = "config_${Type}_${mode}.json"
    $data   = "dataset_${Type}_${mode}.dat"

    if (-not (Test-Path $data)) {
        Write-Host "[$idx/$total] 跳过 $mode — 数据集 $data 不存在，请先运行 generate.py" -ForegroundColor Yellow
        continue
    }

    Write-Host "[$idx/$total] 验证 $mode ..." -ForegroundColor Yellow
    Write-Host "  config: $config" -ForegroundColor Gray
    Write-Host "  data:   $data" -ForegroundColor Gray

    $outdir = "results_validation\${Type}_${mode}"

    python validate.py `
        --config $config `
        --data $data `
        --spmf ..\spmf.jar `
        --outdir $outdir `
        --steps 1 2 3

    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ❌ $mode 验证失败 (exit $LASTEXITCODE)" -ForegroundColor Red
    } else {
        Write-Host "  ✅ $mode 验证通过" -ForegroundColor Green
    }
    Write-Host ""
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "验证完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "查看结果：" -ForegroundColor White
foreach ($mode in $Modes) {
    Write-Host "  - results_validation\${Type}_${mode}\full_report.json"
}
Write-Host ""
