# Run from anywhere; uses the backend's pinned requirements (no venv to manage).
# PowerShell doesn't support && - use semicolons or separate lines
#
# Optimal line tool (docs\superpowers\specs\2026-12-04-optimal-line-design.md).
#
#   .\OPTIMAL_LINE.ps1 --validate                 geometry gates V-C1 / V-G on every track with recordings
#   .\OPTIMAL_LINE.ps1 --validate --track fuji    one track
#   .\OPTIMAL_LINE.ps1 --file <recording.duckdb>  one recording's optimal line (~15 min; Le Mans ~37 min)
#   .\OPTIMAL_LINE.ps1 --all --report             every recording (a day or more; restartable), then the report
#   .\OPTIMAL_LINE.ps1 --report                   best lap vs the optimal line per cached file, gate V-T5
#   .\OPTIMAL_LINE.ps1 --stage2-check --file <recording.duckdb> [--laps 1,2] [--track-only] [--n-sigma 0.01]
#                                                 stage 2: identification, envelopes, V-D1 per qualifying lap
#   .\OPTIMAL_LINE.ps1 --stage2-corners --file <recording.duckdb> [--windows T5:650:1150,...]
#                                                 stage 2: free optimum per corner vs stage 1 and the laps
#
# casadi (IPOPT) is a host-tool dependency of stage 2 only: added here, not in backend\requirements.txt.
#
# Needs the corridor and topography built first: .\BUILD_TRACK_REFERENCE.ps1 --topography-only,
# then .\BUILD_TRACK_REFERENCE.ps1 --corridor-only. Recordings are opened read-only.
$repo = Resolve-Path "$PSScriptRoot\..\.."
Push-Location $repo
try {
    uv run --no-project --with-requirements backend\requirements.txt --with casadi python -I backend\tools\optimal_line.py @args
} finally {
    Pop-Location
}
