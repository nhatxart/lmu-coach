# Q3: can the point mass produce a late apex at all? (strong drive and/or near-free braking), R40 and R15
$d = 'docs/superpowers/spikes/optimal-line'
$out = "$d/out/q3_simple2.txt"
'' | Set-Content $out
$w = '--with', 'casadi', '--with', 'numpy', '--with', 'scipy', '--with', 'duckdb', '--with', 'fastapi', '--with', 'pydantic'
foreach ($R in @('40', '15')) {
    $env:SPIKE_R = $R
    foreach ($s in @('1.5,1.5,5.0', '1.5,3.0,5.0', '1.5,3.0,1.5', '1.5,0.4,5.0')) {
        "== R$R simple mu,amax,bmax = $s" | Tee-Object -FilePath $out -Append
        $lines = uv run --no-project @w python -u "$d/q2_curvi.py" base A "--simple=$s" 2>$null
        $lines | Where-Object { $_ -cmatch 'NLP free|free :' } | Tee-Object -FilePath $out -Append
    }
}
