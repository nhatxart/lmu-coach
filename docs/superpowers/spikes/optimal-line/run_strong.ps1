# Q3/Q5: the "strong" car (kt, kb, power x3) in the collocation NLP, R40
$d = 'docs/superpowers/spikes/optimal-line'
$w = '--with', 'casadi', '--with', 'numpy', '--with', 'scipy', '--with', 'duckdb', '--with', 'fastapi', '--with', 'pydantic'
foreach ($s in @('A', 'opt')) {
    $lines = uv run --no-project @w python -u "$d/q2_curvi.py" strong $s 2>$null
    $lines | Where-Object { $_ -cmatch 'NLP|free :|optimiser' } | Tee-Object -FilePath "$d/out/q3_strong.txt" -Append
}
