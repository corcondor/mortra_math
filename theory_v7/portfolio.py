"""Run identical joint-frame scheduler on alternative algebraic decompositions."""
from moving_frame import *
import sys
sys.path.insert(0,str(ROOT/'theory_v4'))
from tower import tower_candidates
from eval_crt import auxiliary_cert
from structure import quotient_cert
p=0x1053;s,T=seed_cert();rows=[]
for name,c in [('physical',s),('karatsuba',quotient_cert(p,2)),('auxiliary_crt',auxiliary_cert(p)),*[(f'tower_d{v["d"]}_inf{v["infinity"]}',v['certificate']) for v in tower_candidates(p)]]:
 g,order,r=run_portfolio(c,T,12,0,64);rows.append(dict(name=name,**r));print(name,r['moving'],flush=True)
(ROOT/'theory_v7'/'portfolio.json').write_text(json.dumps(rows,indent=2))
