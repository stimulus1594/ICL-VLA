import re, sys, statistics as st
pat = re.compile(r"Training:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:?]+),\s*([0-9.]+)s/it,\s*latent_loss=([0-9.]+), action_loss=([0-9.]+), step=(\d+), grad_norm=([0-9.]+), lr=([0-9.e+-]+)(?:, optimizer_step=skipped)?, mcp_loss=([0-9.]+)")
rows = {}
skipped = 0
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'replace').replace('\r', '\n')
for line in txt.split('\n'):
    if 'optimizer_step=skipped' in line: skipped += 1
    m = pat.search(line)
    if m:
        step = int(m.group(8))
        rows[step] = dict(total=int(m.group(2)), elapsed=m.group(3), sit=float(m.group(5)), lat=float(m.group(6)), act=float(m.group(7)), gn=float(m.group(9)), lr=float(m.group(10)), mcp=float(m.group(11)))
steps = sorted(rows)
last = rows[steps[-1]]
print(f"parsed {len(steps)} steps, last step={steps[-1]} of {last['total']}, elapsed={last['elapsed']}, skipped-step lines={skipped}")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
for lo in range(0, steps[-1]+1, B):
    w = [rows[s] for s in steps if lo <= s < lo+B]
    if not w: continue
    f = lambda k: st.mean(x[k] for x in w)
    print(f"  steps {lo:6d}-{min(lo+B-1, steps[-1]):6d}: latent={f('lat'):.4f} action={f('act'):.5f} mcp={f('mcp'):.4f} grad_norm={f('gn'):.3f} s/it(median)={st.median(x['sit'] for x in w):.2f}")
