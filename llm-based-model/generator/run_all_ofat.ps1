# ========================================
# OFAT (One-Factor-At-a-Time) 完整生成 + 验证脚本
# ========================================
# 使用方法:
#   .\run_all_ofat.ps1                                # FIM 全部 5 维度
#   .\run_all_ofat.ps1 -BaseConfig config_huim_minimal.json -Prefix huim  # HUIM
# ========================================

param(
    [string]$BaseConfig = "config_fim_minimal.json",
    [string]$Prefix = "fim",
    [int]$ChunkSize = 50
)

$ErrorActionPreference = "Stop"
Set-Location -Path "C:\Users\diaod\Desktop\project-ter\generator"

Write-Host "=== OFAT 完整验证 ($Prefix) ===" -ForegroundColor Cyan
Write-Host "Base config: $BaseConfig" -ForegroundColor Cyan
Write-Host ""

# 定义 OFAT 维度
$dimensions = @(
    @{Name="density";          Values="0.01 0.05 0.10 0.20 0.40"},
    @{Name="avg_length";       Values="3 5 8 15 25"},
    @{Name="noise_ratio";      Values="0 0.1 0.2 0.4 0.6"},
    @{Name="num_items";        Values="20 100 500 1000 2000"},
    @{Name="num_transactions"; Values="100 500 2000 5000 10000"}
)

$total = $dimensions.Count

for ($i = 0; $i -lt $total; $i++) {
    $dim = $dimensions[$i]
    $idx = $i + 1
    $outdir = "../ofat_datasets/${Prefix}_$($dim.Name)"

    Write-Host "[$idx/$total] 生成 $($dim.Name) 系列..." -ForegroundColor Yellow
    python generate_ofat.py `
        --base-config $BaseConfig `
        --param $dim.Name `
        --values $dim.Values.Split(" ") `
        --outdir $outdir `
        --chunk-size $ChunkSize

    Write-Host "[$idx/$total] 验证 $($dim.Name) 系列..." -ForegroundColor Green
    python validate.py `
        --ofat-dir $outdir `
        --ofat-param $dim.Name `
        --spmf ..\spmf.jar `
        --steps 4
    Write-Host ""
}

Write-Host "=== 完成！所有 OFAT 验证已完成 ===" -ForegroundColor Green
Write-Host "查看结果："
Write-Host "  - results_validation/step4/step4_ofat_results.csv"
Write-Host "  - results_validation/step4/*.png"
