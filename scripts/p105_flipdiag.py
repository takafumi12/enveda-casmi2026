"""PROP-105 段 1: GL2 add の identity control で入れ替わった組の保存の差を出す診断 (p105-s1c の停止、2026-10-27)"""
import sys, os, json, math
sys.path.insert(0, 'scripts')
import p104_replay as P
P.T0 = os.path.abspath('data/processed/p105/s1/nb')
for lane in ['rest_0','rest_1']:
    SAVED = {k: dict(v) for k, v in (P.cap(lane, 26).get('GL2_SCORES') or {}).items()}
    out = json.load(open(f'data/processed/p105/add/d_s1_{lane}/gl_work/gl_out.json'))
    ctl = json.load(open(f'data/processed/p105/add/d_s1_{lane}/control.json'))['control']
    gaps=[]
    for c in ctl:
        m=c['molecule_id']; cs=[k for k in SAVED[m] if SAVED[m][k] is not None and math.isfinite(SAVED[m][k]) and out.get(m,{}).get(k) is not None]
        a=[SAVED[m][k] for k in cs]; b=[out[m][k] for k in cs]
        srt=sorted(a,reverse=True)
        for i in range(len(a)):
            for j in range(i+1,len(a)):
                if a[i]!=a[j] and (a[i]-a[j])*(b[i]-b[j])<=0:
                    ri=srt.index(a[i])+1; rj=srt.index(a[j])+1
                    print(lane, m, 'saved gap', round(abs(a[i]-a[j]),6), 'new gap', round(abs(b[i]-b[j]),6), 'ranks', ri, rj)
        # 最小の保存の差
        ds=sorted(abs(srt[i]-srt[i+1]) for i in range(len(srt)-1))
        gaps.append((m, c['max_abs'], ds[0] if ds else None))
    print(lane, 'min adjacent saved gap per ctl mol vs max_abs', [(g[0][-6:], round(g[1],5), round(g[2],6)) for g in gaps])
