from moving_frame import *
s,T=seed_cert();t=time.monotonic();g,o,r=run_portfolio(s,T,12,0,1024);print(r)
(ROOT/'theory_v7'/'qcc_extended_schedule.json').write_text(json.dumps(dict(order=o,gates=g),separators=(',',':')))
(ROOT/'theory_v7'/'extended_summary.json').write_text(json.dumps(dict(**r,seconds=time.monotonic()-t),indent=2))
