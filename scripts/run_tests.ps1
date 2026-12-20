$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$suites = @(
    @{ Name = 'cad2bim core (40 tests)'; Path = 'CAD2BIM_Start\cad2bim\test_cad2bim.py' },
    @{ Name = 'v0.6 regression'; Path = 'CAD2BIM_Start\cad2bim\test_v06.py' },
    @{ Name = 'v0.7 regression'; Path = 'CAD2BIM_Start\cad2bim\test_v07.py' },
    @{ Name = 'workbench (8 tests)';     Path = 'CAD2BIM_Start\workbench\test_workbench.py' },
    @{ Name = 'stair_review (10 tests)'; Path = 'CAD2BIM_Start\workbench\test_stair_review.py' },
    @{ Name = 'v03 baseline (9 tests)';  Path = 'CAD2BIM_Start\v03\test_v03.py' }
)

$failed = @()
foreach ($s in $suites) {
    $full = Join-Path $repoRoot $s.Path
    Write-Host "`n=== Running $($s.Name) ===" -ForegroundColor Cyan
    & python -X utf8 $full
    if ($LASTEXITCODE -ne 0) {
        $failed += $s.Name
    }
}

Write-Host "`n========================================" -ForegroundColor Cyan
if ($failed.Count -gt 0) {
    Write-Host ("FAILED suites: " + ($failed -join ', ')) -ForegroundColor Red
    exit 1
}
Write-Host "ALL TEST SUITES PASSED." -ForegroundColor Green
