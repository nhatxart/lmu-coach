# Run from anywhere; uses the backend's pinned requirements (no venv to manage).
# PowerShell doesn't support && - use semicolons or separate lines
#
# Build the track reference (corners, straights, names) used by the coach. No LLM involved.
#
#   .\BUILD_TRACK_REFERENCE.ps1                         every catalog track, from the local cache
#   .\BUILD_TRACK_REFERENCE.ps1 --track fuji --details  one track, list every corner
#   .\BUILD_TRACK_REFERENCE.ps1 --track newtrack --fetch   new track: download OSM/Wikipedia once
#
# Also builds <slug>.topography.json (height, banking, kerb paint for the 3D chase view) for
# every track that has recordings:
#   .\BUILD_TRACK_REFERENCE.ps1 --topography-only   only that file; corners/names untouched, no downloads
#   .\BUILD_TRACK_REFERENCE.ps1 --no-topography     skip it
#   add --sessions <dir> to read recordings from another folder (opened read-only)
#   kept laps in data\reference_laps feed the topography too (once); --reference <dir> reads another
#   folder, --reference= (empty, with the =; a bare "" is dropped by PowerShell) skips them
#
# And <slug>.corridor.json (centre path, track edges, usable width; optimal line) from the same
# recordings, with one coverage line per layout:
#   corridor: <slug> L=<m> both=<%> left_only=<%> right_only=<%> none=<%> unstable=<%> files=<n> survey=<n>
#   .\BUILD_TRACK_REFERENCE.ps1 --corridor-only     only that file (kerbs from the saved topography)
#   .\BUILD_TRACK_REFERENCE.ps1 --no-corridor       skip it
#   .\BUILD_TRACK_REFERENCE.ps1 --survey <file>.duckdb        list every lap of a recording as survey laps
#   .\BUILD_TRACK_REFERENCE.ps1 --survey <file>.duckdb:2,3    ... or laps 2 and 3; then builds
#   Survey laps (slow laps along the edges) go to data\track_reference\survey_laps.json: they
#   measure edges and topography, and are left out of the ideal-lap fits and the input maps.
$repo = Resolve-Path "$PSScriptRoot\..\.."
Push-Location $repo
try {
    uv run --no-project --with-requirements backend\requirements.txt python -I backend\tools\build_track_reference.py @args
} finally {
    Pop-Location
}
