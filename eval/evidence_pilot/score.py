"""Validate pilot outputs and summarize paired refusal and laptop latency."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'eval')]
from answer_eval import Hit, subset_questions
from audioqa.verify import verify

ARMS=('baseline','evidence_first')


def load(folder, ids):
    meta=json.loads((folder/'run_info.json').read_text())
    for name in ('answer.py','dev_inputs.jsonl'):
        k='answer_sha256' if name=='answer.py' else 'inputs_sha256'
        assert hashlib.sha256((P/'cloud_data'/name).read_bytes()).hexdigest()==meta[k]
    assert meta['rows']==len(ids) and meta['predictions']==2*len(ids)
    assert all(d['digest'].startswith('56671c2ab938') for d in meta['details'])
    rows={}
    for f in folder.glob('predictions-*.jsonl'):
        for line in f.read_text().splitlines():
            r=json.loads(line); k=(r['id'],r['arm'])
            assert k not in rows and r['gen_s']>0 and r['ttft_s']>0
            rows[k]=r
    assert set(rows)=={(i,a) for i in ids for a in ARMS}
    return rows


def interval(a):
    return np.percentile(a,[2.5,97.5]).tolist()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cloud',type=Path,default=P/'cloud_results'); ap.add_argument('--laptop',type=Path,default=P/'laptop');a=ap.parse_args()
    qs={q['id']:q for q in subset_questions()}; meta={r['id']:r for r in map(json.loads,(P/'cloud_data/dev_inputs.jsonl').read_text().splitlines())}
    order=sorted(meta,key=lambda i:hashlib.sha256(('evidence-pilot-v1:'+i).encode()).digest()); assert len(order)==119 and set(qs)==set(meta)
    cloud=load(a.cloud,order); lap=load(a.laptop,order[:60]); rng=np.random.default_rng(41)
    sysout={(i,arm):verify(cloud[i,arm]['raw'],[Hit(x) for x in meta[i]['hits']]) for i in order for arm in ARMS}
    scores={}
    for g in ('answerable','unanswerable'):
        ids=[i for i in order if qs[i]['answerable']==(g=='answerable')]; n=len(ids)
        ba,ef=(np.array([not sysout[i,arm].answerable for i in ids],dtype=int) for arm in ARMS)
        dist=(ef-ba)[rng.integers(0,n,(5000,n))].mean(axis=1)
        scores[g]={'n':n,'small_sample':n<30,'baseline_refused':int(ba.sum()),'evidence_first_refused':int(ef.sum()),
                   'newly_refused':int(((ef==1)&(ba==0)).sum()),'no_longer_refused':int(((ef==0)&(ba==1)).sum()),
                   'paired_refusal_rate_delta_ci95':interval(dist)}
    lat={}
    for k in ('ttft_s','gen_s'):
        x,y=(np.array([lap[i,arm][k] for i in order[:60]]) for arm in ARMS);ix=rng.integers(0,len(x),(5000,len(x)))
        lat[k]={}
        for q in (.5,.95):
            bx,by=np.quantile(x[ix],q,axis=1),np.quantile(y[ix],q,axis=1)
            lat[k][q]={'n':len(x),'baseline':float(np.quantile(x,q)), 'evidence_first':float(np.quantile(y,q)),
                       'baseline_ci95':interval(bx), 'evidence_first_ci95':interval(by), 'paired_delta_ci95':interval(by-bx)}
    payload={'refusal':scores,'laptop_latency':lat,'invalid_json':{a:sum(cloud[i,a]['raw'] is None for i in order) for a in ARMS}}
    (P/'pilot_scores.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload))


if __name__=='__main__':
    if os.environ.get('AQA_STAGE') or os.environ.get('AQA_ALL'):
        raise RuntimeError('Run against the audited development set only')
    main()
