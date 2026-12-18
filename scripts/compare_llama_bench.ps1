# Compares JX-VGPU decode throughput against llama.cpp on the same GGUF models.
#
# Protocol (see BENCHMARKING.md):
#   - fixed prompt, temperature 0, seed 42, 8 threads, 32 generated tokens, EOS ignored
#   - 1 warm-up run + median of 5 measured runs
#   - JX and llama.cpp runs are interleaved so thermal drift affects both engines equally
#   - decode ratio gate: JX tok/s / llama.cpp tok/s >= 1.10 on every model
#   - prefill throughput is reported separately (target >= 1.0x, not a gate)
#
# Usage:
#   pwsh scripts/compare_llama_bench.ps1
#   pwsh scripts/compare_llama_bench.ps1 -Runs 3 -NoGate
#   pwsh scripts/compare_llama_bench.ps1 -Models 'models\qwen2.5-7b-instruct-q3_k_m.gguf'

[CmdletBinding()]
param(
    [int]$Runs = 5,
    [int]$Threads = 8,
    [int]$Tokens = 32,
    [string]$Prompt = 'Once upon a time',
    [string[]]$Models = @(
        'models\qwen2.5-7b-instruct-q3_k_m.gguf',
        'C:\Users\Administrator\Downloads\jxai-main (1)\jxai-main\models\real\qwen2.5-0.5b-instruct-q4_k_m.gguf'
    ),
    [string]$JxExe = '',
    [string]$LlamaExe = '',
    [bool]$Preload = $true,
    [switch]$NoGate
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot

if (-not $JxExe) { $JxExe = Join-Path $repoRoot 'target\release\jxvgpu.exe' }
if (-not $LlamaExe) { $LlamaExe = Join-Path $env:TEMP 'llama.cpp\build\bin\Release\llama-cli.exe' }

foreach ($exe in @($JxExe, $LlamaExe)) {
    if (-not (Test-Path -LiteralPath $exe)) {
        throw "Executable not found: $exe"
    }
}

function Get-Median {
    param([double[]]$Values)
    $sorted = @($Values | Sort-Object)
    $n = $sorted.Count
    if ($n -eq 0) { return [double]::NaN }
    if ($n % 2 -eq 1) { return $sorted[[int](($n - 1) / 2)] }
    return ($sorted[$n / 2 - 1] + $sorted[$n / 2]) / 2.0
}

function Invoke-Preload {
    # Touch every page of the model file so mmap page faults are not timed and
    # neither engine benefits from the other's page-cache warming.
    param([string]$Path)
    if (-not $Preload) { return }
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $buf = New-Object byte[] (4MB)
        while ($fs.Read($buf, 0, $buf.Length) -gt 0) { }
    } finally {
        $fs.Dispose()
    }
}

function Invoke-JxOnce {
    param([string]$ModelPath)
    $json = & $JxExe --json infer --model $ModelPath --prompt $Prompt `
        --max-tokens $Tokens --temperature 0 --seed 42 --threads $Threads 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "jxvgpu failed ($LASTEXITCODE): $json"
    }
    $text = ($json | Out-String)
    $start = $text.IndexOf('{')
    if ($start -lt 0) { throw "jxvgpu did not emit JSON: $text" }
    $report = $text.Substring($start) | ConvertFrom-Json
    return [pscustomobject]@{
        Decode  = [double]$report.output.raw.decode_tokens_per_sec
        Prefill = [double]$report.output.raw.prefill_tokens_per_sec
    }
}

function Invoke-LlamaOnce {
    param([string]$ModelPath)
    $output = & $LlamaExe -m $ModelPath -p $Prompt -n $Tokens --temp 0 -s 42 `
        -t $Threads --ignore-eos --show-timings --no-warmup -st --no-display-prompt 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "llama-cli failed ($LASTEXITCODE): $($output | Out-String)"
    }
    $text = ($output | Out-String)
    $prefillMatch = [regex]::Match($text, 'prompt eval time\s*=.*?([\d.]+) tokens per second')
    $decodeMatch = [regex]::Match($text, 'llama_perf_context_print:\s+eval time\s*=.*?([\d.]+) tokens per second')
    if (-not $prefillMatch.Success -or -not $decodeMatch.Success) {
        # Compact single-line summary emitted by the in-app conversation UI.
        $compact = [regex]::Match($text, '\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]')
        if ($compact.Success) {
            return [pscustomobject]@{
                Decode  = [double]::Parse($compact.Groups[2].Value, [Globalization.CultureInfo]::InvariantCulture)
                Prefill = [double]::Parse($compact.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture)
            }
        }
    }
    if (-not $prefillMatch.Success -or -not $decodeMatch.Success) {
        throw "could not parse llama.cpp timings: $text"
    }
    return [pscustomobject]@{
        Decode  = [double]::Parse($decodeMatch.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture)
        Prefill = [double]::Parse($prefillMatch.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture)
    }
}

$results = @()
foreach ($model in $Models) {
    $resolved = $model
    if (-not [System.IO.Path]::IsPathRooted($resolved)) {
        $resolved = Join-Path $repoRoot $resolved
    }
    if (-not (Test-Path -LiteralPath $resolved)) {
        throw "Model not found: $resolved"
    }

    Write-Host ""
    Write-Host "=== $([System.IO.Path]::GetFileName($resolved)) ===" -ForegroundColor Cyan
    Write-Host "warm-up..."
    Invoke-Preload $resolved
    $null = Invoke-JxOnce $resolved
    Invoke-Preload $resolved
    $null = Invoke-LlamaOnce $resolved

    $jxDecode = @()
    $jxPrefill = @()
    $llDecode = @()
    $llPrefill = @()
    for ($i = 1; $i -le $Runs; $i++) {
        # Alternate which engine runs first so ordering does not bias the ratio.
        if ($i % 2 -eq 1) {
            Invoke-Preload $resolved
            $jx = Invoke-JxOnce $resolved
            Invoke-Preload $resolved
            $ll = Invoke-LlamaOnce $resolved
        } else {
            Invoke-Preload $resolved
            $ll = Invoke-LlamaOnce $resolved
            Invoke-Preload $resolved
            $jx = Invoke-JxOnce $resolved
        }
        $jxDecode += $jx.Decode
        $jxPrefill += $jx.Prefill
        $llDecode += $ll.Decode
        $llPrefill += $ll.Prefill
        Write-Host ("  run {0}/{1}: JX {2,7:F2} tok/s | llama {3,7:F2} tok/s (decode)" -f $i, $Runs, $jx.Decode, $ll.Decode)
    }

    $jxd = Get-Median $jxDecode
    $lld = Get-Median $llDecode
    $jxp = Get-Median $jxPrefill
    $llp = Get-Median $llPrefill
    $decodeRatio = $jxd / $lld
    $prefillRatio = $jxp / $llp
    $pairRatios = @()
    for ($i = 0; $i -lt $Runs; $i++) { $pairRatios += $jxDecode[$i] / $llDecode[$i] }
    $pairRatioMedian = Get-Median $pairRatios
    $gate = $decodeRatio -ge 1.10

    $results += [pscustomobject]@{
        Model        = [System.IO.Path]::GetFileName($resolved)
        JxDecode     = $jxd
        LlamaDecode  = $lld
        DecodeRatio  = $decodeRatio
        JxPrefill    = $jxp
        LlamaPrefill = $llp
        PrefillRatio = $prefillRatio
        PairRatioMedian = $pairRatioMedian
        DecodeGate   = $gate
    }

    $color = if ($gate) { 'Green' } else { 'Red' }
    Write-Host ("  decode : JX {0:F2} | llama {1:F2} | ratio {2:F3}x  [{3}]" -f `
        $jxd, $lld, $decodeRatio, $(if ($gate) { 'PASS >= 1.10' } else { 'FAIL < 1.10' })) -ForegroundColor $color
    Write-Host ("  paired-ratio median: {0:F3}x" -f $pairRatioMedian)
    Write-Host ("  prefill: JX {0:F2} | llama {1:F2} | ratio {2:F3}x" -f $jxp, $llp, $prefillRatio)
}

Write-Host ""
Write-Host "=== Summary (median of $Runs, $Threads threads, $Tokens tokens) ===" -ForegroundColor Cyan
$results | Format-Table Model, JxDecode, LlamaDecode, DecodeRatio, PairRatioMedian, DecodeGate, JxPrefill, LlamaPrefill, PrefillRatio -AutoSize

$failed = @($results | Where-Object { -not $_.DecodeGate })
if ($failed.Count -gt 0) {
    Write-Host ("DECODE GATE FAILED on {0} model(s): {1}" -f $failed.Count, (($failed | ForEach-Object Model) -join ', ')) -ForegroundColor Red
    if (-not $NoGate) { exit 1 }
} else {
    Write-Host "DECODE GATE PASSED on all models (>= 1.10x vs llama.cpp)." -ForegroundColor Green
}
