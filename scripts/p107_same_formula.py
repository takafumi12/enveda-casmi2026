"""PROP-107 考察: 門を通った分子を「pc₀ と e1₁ が同じ式か」で分けた得・損 (派生案 ② の下見、記述)。出力 experiments/evidence/p107-s0-judge/same_formula.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p107_same_formula.py"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import pandas as pd
import p107_score as S107, p105_score as S105, p085_score as S85
from p107_loss_mech import form
T=S105.truth()
TY=pd.read_parquet(os.path.join(S107.MAIN,'processed/p107/score/gate8_types.parquet'))
out={}
for pn in ('mb32','pep84','rest1172','e180_400','jnp_c1'):
    L,metas,eng,mids=S107.load_panel(pn)
    g=TY[TY.panel==pn]
    ms=list(g.molecule_id)
    Rk=S85.Ranker([(m,L[('base','v4')][m]) for m in ms],T)
    same={m:(lambda v:len(v)>1 and form(v[0][1])==form(v[1][1]))(S107.keyed(Rk,L[('base','v4')][m],2)) for m in ms}
    g=g.assign(same=g.molecule_id.map(same))
    out[pn]=dict(gated=len(g),same_formula=int(g.same.sum()),
       gain=int((g.d_post>0).sum()),gain_same=int(((g.d_post>0)&g.same).sum()),
       loss=int((g.d_post<0).sum()),loss_same=int(((g.d_post<0)&g.same).sum()),
       sum_d_same=round(float(g[g.same].d_post.sum()),3),sum_d_diff=round(float(g[~g.same].d_post.sum()),3))
print(json.dumps(out,ensure_ascii=False))
json.dump(out,open(os.path.join(os.path.dirname(HERE),'experiments/evidence/p107-s0-judge/same_formula.json'),'w'),ensure_ascii=False,indent=1)
