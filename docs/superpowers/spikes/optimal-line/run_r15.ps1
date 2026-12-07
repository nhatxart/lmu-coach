# Q3: slow corner (rectangle with 90 deg R15 corners): optimise + NLP per car, and the textbook point mass
$env:SPIKE_R = '15'
$d = 'docs/superpowers/spikes/optimal-line'
$out = "$d/out/q3_r15.txt"
'' | Set-Content $out
$w = '--with', 'numpy', '--with', 'scipy', '--with', 'duckdb', '--with', 'fastapi', '--with', 'pydantic'
uv run --no-project @w python -u "$d/q3_sweep.py" base kt0.5 pow0.35 kb2 2>$null | Tee-Object -FilePath $out -Append
foreach ($v in @('base', 'kt0.5', 'pow0.35', 'kb2')) {
    $lines = uv run --no-project --with casadi @w python -u "$d/q2_curvi.py" $v A 2>$null
    $lines | Where-Object { $_ -cmatch 'NLP|free :|optimiser' } | Tee-Object -FilePath $out -Append
}
foreach ($s in @('1.5,1.5,1.5', '1.5,0.75,1.5', '1.5,0.4,1.5')) {
    "== simple $s" | Tee-Object -FilePath $out -Append
    $lines = uv run --no-project --with casadi @w python -u "$d/q2_curvi.py" base A "--simple=$s" 2>$null
    $lines | Where-Object { $_ -cmatch 'NLP free|free :' } | Tee-Object -FilePath $out -Append
}
