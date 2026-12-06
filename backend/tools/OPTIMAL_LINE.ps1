# Run from anywhere; uses the backend's pinned requirements (no venv to manage).
# PowerShell doesn't support && - use semicolons or separate lines
#
# Optimal line tool (docs\superpowers\specs\2026-12-04-optimal-line-design.md).
#
#   .\OPTIMAL_LINE.ps1 --validate                 geometry gates V-C1 / V-G on every track with recordings
#   .\OPTIMAL_LINE.ps1 --validate --track fuji    one track
#
# Needs the corridor and topography built first: .\BUILD_TRACK_REFERENCE.ps1 --topography-only,
# then .\BUILD_TRACK_REFERENCE.ps1 --corridor-only. Recordings are opened read-only.
$repo = Resolve-Path "$PSScriptRoot\..\.."
Push-Location $repo
try {
    uv run --no-project --with-requirements backend\requirements.txt python -I backend\tools\optimal_line.py @args
} finally {
    Pop-Location
}
