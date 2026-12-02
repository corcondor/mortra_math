import json,subprocess,tempfile,time,sys
from pathlib import Path
D=Path(__file__).resolve().parent
name=sys.argv[1] if len(sys.argv)>1 else 'qcc_moving_schedule.json'; s=json.loads((D/name).read_text());g=s['gates'];data=[str(len(g))]+['0 %d %d -1'%(x[1],x[2]) if x[0]=='CX' else '1 %d %d %d'%tuple(x[1:]) for x in g]
t=time.monotonic()
with tempfile.TemporaryDirectory() as tmp:
 exe=Path(tmp)/'verify';subprocess.run(['g++','-O3','-std=c++17',str(D/'exhaustive.cpp'),'-o',str(exe)],check=True)
 out=json.loads(subprocess.run([str(exe)],input='\n'.join(data)+'\n',text=True,capture_output=True,check=True).stdout)
out['seconds_including_compile']=time.monotonic()-t;out['schedule']=name;(D/('exhaustive_'+Path(name).stem+'.json')).write_text(json.dumps(out,indent=2));print(out)
