# Run from anywhere; uses the backend's pinned requirements (no venv to manage).
# PowerShell doesn't support && - use semicolons or separate lines
#
# Ideal inputs validation (design 2026-11-24-ideal-inputs-1lite section 7): every file of the
# section 7 list, one `--fit X --sim X --holdout odd --inputs` run each (maps per file: even
# laps fitted, odd laps tested). Read-only on the recordings; reductions are cached in
# %TEMP%\ideal_lap_cache. A file with fewer than 3 qualifying laps is reported as excluded.
#
#   .\IDEAL_INPUTS_RUN_ALL.ps1                                   defaults below, output to %TEMP%
#   .\IDEAL_INPUTS_RUN_ALL.ps1 -SessionsDir D:\lmu\sessions -Out C:\temp\inputs.txt
#   .\IDEAL_INPUTS_RUN_ALL.ps1 -Only Ferrari                     only the files whose label matches
# Defaults (empty below): the MAIN checkout's data\sessions and data\track_reference, found at run
# time from git (the parent of the common .git dir), so a run from a worktree reads the real files.
param(
    [string]$SessionsDir = "",
    [string]$TrackReferenceDir = "",
    [string]$Out = "$env:TEMP\ideal_inputs_report.txt",
    [string]$JsonDir = "$env:TEMP\ideal_inputs_json",
    [string]$Only = ""
)

# Section 7: the HF1 pairs of the ideal-lap section 9 list (steering gated), then the old-recorder
# (v4) files, gated on brake and throttle only. Label = what the summary calls the file.
$files = @(
    @("Porsche COTA 11-09",          "_92_LM-2026-11-09T04_29_26Z"),
    @("Porsche Barcelona 10-18 #91", "_91_LM-2026-10-18T03_03_57Z"),
    @("Porsche Barcelona 10-26 a",   "_92_WEC-2026-10-26T03_24_16Z"),
    @("Porsche Barcelona 10-26 b",   "_92_WEC-2026-10-26T03_47_50Z"),
    @("Porsche Road Atlanta 10-26",  "_92_WEC-2026-10-26T04_07_00Z"),
    @("Porsche Road Atlanta 10-27",  "_92_WEC-2026-10-27T04_52_48Z"),
    @("Porsche Fuji 10-19",          "_92_LM-2026-10-19T22_49_27Z"),
    @("Porsche Sebring 10-15",       "_92_WEC-2026-10-15T03_31_24Z"),
    @("BMW M4 Fuji 10-14",           "_69_LP-2026-10-14T03_43_22Z"),
    @("BMW M4 Fuji 10-15",           "_69_LP-2026-10-15T03_10_17Z"),
    @("BMW M4 Fuji 10-19",           "_69_LM-2026-10-19T23_18_37Z"),
    @("BMW M4 Imola 10-22",          "_69_LM-2026-10-22T03_53_48Z"),
    @("Mustang COTA 10-15",          "_88_WEC-2026-10-15T03_45_43Z"),
    @("Ferrari COTA 10-27",          "_50_WEC-2026-10-27T23_21_49Z"),
    @("Ferrari COTA 10-30",          "_50_WEC-2026-10-30T03_57_04Z"),
    @("Ferrari Road Atlanta 10-18",  "_50_WEC-2026-10-18T04_57_04Z"),
    @("BMW Hybrid Daytona 10-29",    "_15_LM-2026-10-29T03_48_22Z"),
    @("Genesis Sarthe 10-18",        "_17_LM-2026-10-18T04_39_42Z"),
    @("Genesis Sarthe 11-09",        "_17_LM-2026-11-09T05_20_27Z"),
    @("Valkyrie Sarthe 10-21",       "_007_LM-2026-10-21T03_04_37Z"),
    @("v4 Aston Road Atlanta 10-02", "_007_WEC-2026-10-02T22_37_51Z"),
    @("v4 Aston Road Atlanta 10-04 a", "_007_LM-2026-10-04T06_14_03Z"),
    @("v4 Aston Road Atlanta 10-04 b", "_007_WEC-2026-10-04T05_34_03Z"),
    @("v4 Aston Road Atlanta 10-04 c", "_007_WEC-2026-10-04T05_50_55Z"),
    @("v4 Cadillac Road Atlanta 10-02 a", "_12_LM-2026-10-02T23_19_28Z"),
    @("v4 Cadillac Road Atlanta 10-02 b", "_12_LM-2026-10-02T23_40_54Z"),
    @("v4 Lexus Road Atlanta 09-26", "_78_WEC-2026-09-26T06_11_13Z")
)

$repo = Resolve-Path "$PSScriptRoot\..\.."
if (-not $SessionsDir -or -not $TrackReferenceDir) {
    $common = git -C $PSScriptRoot rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE -ne 0 -or -not $common) { throw "not in a git checkout: pass -SessionsDir and -TrackReferenceDir" }
    $main = Split-Path -Parent $common
    if (-not $SessionsDir) { $SessionsDir = Join-Path $main "data\sessions" }
    if (-not $TrackReferenceDir) { $TrackReferenceDir = Join-Path $main "data\track_reference" }
}
$env:TRACK_REFERENCE_DIR = $TrackReferenceDir
New-Item -ItemType Directory -Force $JsonDir | Out-Null
"Ideal inputs I1-I8, $(Get-Date -Format s), sessions $SessionsDir" | Set-Content $Out -Encoding utf8
Push-Location $repo
$jsons = @()
try {
    foreach ($f in $files) {
        if ($Only -and $f[0] -notlike "*$Only*") { continue }
        $json = Join-Path $JsonDir (($f[0] -replace '[^A-Za-z0-9]+', '_') + ".json")
        # a stale JSON of an earlier run must not stand in for a file that wrote none this time
        if (Test-Path $json) { Remove-Item $json }
        $jsons += $json
        # Add-Content -Encoding utf8, not Tee-Object -Append (Windows PowerShell 5 appends UTF-16)
        $lines = @("=== $($f[0])")
        # --no-v8: the drag sensitivity of the ideal lap is not part of this check
        # every line is kept, warnings included: the report is the gate's record
        $lines += uv run --no-project --with-requirements backend\requirements.txt python -I backend\tools\ideal_lap_report.py `
            --sessions-dir $SessionsDir --fit $f[1] --sim $f[1] --holdout odd --inputs --no-v8 --json $json 2>&1 |
            ForEach-Object { "$_" }
        $lines
        Add-Content -Path $Out -Value $lines -Encoding utf8
    }
    # Run summary (user decision D3, 12/3/2026): pass / data_limited / fail / excluded, and the
    # UI-gate verdict = no `fail`. A file that wrote no JSON is counted as "no result".
    # E1/E2 (12/4/2026): < 3 fit laps counts as excluded; a fail of a file in the tool's
    # KNOWN_EXCEPTIONS counts as known_exception and does not fail the verdict.
    if ($jsons.Count) {
        $sum = uv run --no-project --with-requirements backend\requirements.txt python -I backend\tools\ideal_lap_report.py `
            --summary @jsons 2>&1 | ForEach-Object { "$_" }
        $sum
        Add-Content -Path $Out -Value $sum -Encoding utf8
    }
} finally {
    Pop-Location
}
"Output: $Out (JSON per file in $JsonDir)"
