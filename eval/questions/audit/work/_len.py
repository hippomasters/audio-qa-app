import json
p='/workspace/hermes/audio-qa-app/eval/questions/audit/work/packets.jsonl'
rows=[json.loads(l) for l in open(p)]
L=sorted(len(r['prompt'])//4 for r in rows)
print(len(L),L[0],L[len(L)//4],L[len(L)//2],L[3*len(L)//4],L[-1])
print(rows[0].keys())
print(sum(x>20000 for x in L),sum(x>10000 for x in L),sum(x>6000 for x in L))
