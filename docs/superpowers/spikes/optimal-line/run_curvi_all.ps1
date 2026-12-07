# Q2/Q3: the curvilinear NLP for every car variant and start (output out/q2_curvi_all.txt)
$p = 'docs/superpowers/spikes/optimal-line/q2_curvi.py'
$out = 'docs/superpowers/spikes/optimal-line/out/q2_curvi_all.txt'
$runs = @('base A', 'base arc55', 'base arc60', 'kt0.5 A', 'kt0.5 arc55', 'kt0.3 A', 'pow0.35 A', 'pow0.35 arc55', 'pow0.2 A', 'kb2 A', 'kb0.5 A')
'' | Set-Content $out
foreach ($a in $runs) {
    $x = $a.Split(' ')
    $lines = uv run --no-project --with casadi --with numpy --with scipy --with duckdb --with fastapi --with pydantic python -u $p $x[0] $x[1] 2>$null
    $lines | Where-Object { $_ -cnotmatch 'oracle_function|nlp_g failed|^\*|Ipopt|coin-or|^\(' } | Tee-Object -FilePath $out -Append
}
