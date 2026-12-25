import json, glob, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval', '*.json')), key=os.path.getmtime):
    d = json.load(open(f))
    if d.get('n_groups', 0) < (int(sys.argv[1]) if len(sys.argv) > 1 else 0):
        continue
    T = {(r['fold'], r['regime']): r for r in d['table']}
    def c(fold, reg):
        r = T.get((fold, reg))
        return f"{r['d']:+.4f}[{r['lo90']:+.3f},{r['hi90']:+.3f}]" if r and r['n'] else '-'
    pv = d['prov']; dp = (pv['new']['win_vs_coconut'] - pv['base']['win_vs_coconut']) - (pv['new']['win_vs_train'] - pv['base']['win_vs_train'])
    print(f"{d['tag']:28s} n={d['n_groups']:5d} k={len(d['new_feats']):3d} seed={d.get('seed',0)} | ALL {c('all','ALL')} np {c('np','ALL')} | C2 {c('all','C2FAM')} C2wt {c('all','C2FAM_wt')} | C3 {c('all','C3FAM')} | c1 {c('all','c1')} | provgap {dp:+.4f}")
