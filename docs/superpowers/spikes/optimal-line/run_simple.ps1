# Q3: textbook point mass (constant mu 1.5 friction ellipse, drive cap amax, brake cap bmax, no drag)
$p = 'docs/superpowers/spikes/optimal-line/q2_curvi.py'
$out = 'docs/superpowers/spikes/optimal-line/out/q3_simple.txt'
'' | Set-Content $out
foreach ($s in @('1.5,1.5,1.5', '1.5,0.75,1.5', '1.5,0.4,1.5', '1.5,0.2,1.5', '1.5,0.4,3.0', '1.5,1.5,0.4')) {
    "== simple mu,amax,bmax = $s" | Tee-Object -FilePath $out -Append
    $lines = uv run --no-project --with casadi --with numpy --with scipy --with duckdb --with fastapi --with pydantic python -u $p base A "--simple=$s" 2>$null
    $lines | Where-Object { $_ -cmatch 'NLP free|free :' } | Tee-Object -FilePath $out -Append
}
