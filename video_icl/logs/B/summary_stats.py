import json,re,glob
from scipy.stats import binomtest
R='outputs/eval/vid_b'
def load(s,c):
    d={}
    for f in sorted(glob.glob(f'{R}/s{s}/held/{c}/*/task_*.json')):
        j=json.load(open(f))
        for t in j['trials']: d[(f.split('/')[-1],t['init_state'])]=t['success']
    return d
def mc(c1,c2,seeds):
    b=c=0
    for s in seeds:
        a,z=load(s,c1),load(s,c2); assert len(a)==200==len(z)
        for k in a: b+=a[k] and not z[k]; c+=z[k] and not a[k]
    p=binomtest(b,b+c,0.5).pvalue if b+c else 1.0
    return b,c,p
print("| comparison | seeds | A-only | B-only | p (exact McNemar) |\n|---|---|---|---|---|")
for c1,c2 in [('h4','h5'),('h4','h6'),('h1','h2'),('h1','h3')]:
    for name,seeds in [('42',[42]),('43',[43]),('42+43 (400 pairs)',[42,43])]:
        b,c,p=mc(c1,c2,seeds); print(f"| {c1} vs {c2} | {name} | {b} | {c} | {p:.3g} |")
# training curves
for s in (42,43):
    pts=[]
    for l in open(f'logs/vid_b/train_s{s}.log',errors='ignore'):
        m=re.search(r'Step (\d+): grad_norm=([\d.]+), loss=([\d.]+).*step_time=([\d.]+), peak_mem_gb=([\d.]+)',l)
        if m: pts.append(tuple(float(x) for x in m.groups()))
    print(f"\nseed {s}: {len(pts)} log points")
    print("| step | loss | step_time s |\n|---|---|---|")
    for p in pts:
        if int(p[0]) in (0,50,500,1000,2000,4000,6000,8000,10000,12000,14000,16000,18000,19950): print(f"| {int(p[0])} | {p[2]:.4f} | {p[3]:.2f} |")
    import statistics
    st=[p[3] for p in pts if p[0]>0]; print("median step_time",statistics.median(st),"mean",sum(st)/len(st),"peak_mem_gb",max(p[4] for p in pts))
