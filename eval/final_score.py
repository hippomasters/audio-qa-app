"""Score frozen Stage-5 artifacts offline. Run with the project Python."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.update(AQA_STAGE='final', AQA_SUB='kaggle')
from answer_score import OUT, Hit, configs, covers, per_question, required_places, subset_questions

F = OUT.parent
N = 2000
rng = np.random.default_rng(20261217)


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def unique(rows, key):
    out = {r[key]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError(f'duplicate {key}')
    return out


def output(path):
    return unique([x for r in records(path) if r['ok'] for x in r['results']], 'key')


def summary(values, clusters=None, quantile=None):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'n': 0, 'estimate': None, 'ci95': None}
    if not np.isfinite(a).all():
        raise ValueError('non-finite metric')
    if quantile is None and clusters is not None:
        _, ids = np.unique(clusters, return_inverse=True)
        counts = np.bincount(ids)
        sums = np.bincount(ids, weights=a)
        ix = rng.integers(0, len(counts), (N, len(counts)))
        b = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
        estimate = a.mean()
    else:
        ix = rng.integers(0, len(a), (N, len(a)))
        if quantile is None:
            b, estimate = a[ix].mean(axis=1), a.mean()
        else:
            b, estimate = np.quantile(a[ix], quantile, axis=1), np.quantile(a, quantile)
    return {'n': len(a), 'small_sample': len(a) < 30, 'estimate': float(estimate), 'ci95': np.quantile(b, [.025, .975]).tolist()}


def agreement(x, y):
    n = len(x)
    p = float((x == y).mean())
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    spread = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return {'n': n, 'small_sample': n < 30, 'estimate': p,
            'ci95': [max(0., center-spread), min(1., center+spread)]}


def group(q):
    meetings = q['meetings']
    return meetings[0] if len(meetings) == 1 else 'cross_or_unscoped'


def latency(rows, keys):
    return {k: {p: summary([r[k] for r in rows if r[k] is not None], quantile=quantile)
                for p, quantile in [('median', .5), ('p95', .95)]} for k in keys}


def calibration():
    cal = F/'calibration'
    path = cal/'labels.csv'
    if not path.exists():
        path = cal/'lables.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        human = unique(list(csv.DictReader(f)), 'cid')
    items = unique(records(cal/'judge_items.jsonl'), 'cid')
    sample = unique(json.loads((cal/'sample.json').read_text()), 'cid')
    base = F.parents[1]/'kaggle_gen/outputs'
    gem = unique([x for s in (0, 1) for x in records(base/f'judge-gemma-s{s}/judge_gemma.jsonl')], 'cid')
    gpt = {k.rsplit('|', 1)[1]: r for k, r in output(F/'calib/judge/out.jsonl').items()}
    assert len(items) == 100 and human.keys() == gem.keys() == items.keys() == sample.keys()
    assert set(gpt) == {r['id'] for r in items.values() if not r['refused']}
    by = {}
    for metric, classes in [('correctness', 3), ('faithfulness', 2), ('refusal_ok', 2)]:
        pairs = []
        for cid, it in items.items():
            h = human[cid][metric].strip()
            if not h:
                continue
            if it['refused']:
                continue  # fixed by rule; exclude from independent judge agreement
            g, e = gpt[it['id']][metric], gem[cid]['parsed'][metric]
            assert gem[cid]['id'] == it['id'] and sample[cid]['id'] == it['id']
            assert all(type(v) is int and 0 <= v < classes for v in (int(h), g, e)), (cid, metric, g, e)
            pairs.append((int(h), g, e))
        a = np.asarray(pairs)
        ix = rng.integers(0, len(a), (N, len(a)))
        scores = {}
        for left,right,name in [(0,1,'GPT vs human'),(0,2,'Gemma vs human'),(1,2,'GPT vs Gemma')]:
            x,y = a[:,left],a[:,right]
            def kapp(x,y):
                p = (x==y).mean(axis=-1)
                e = sum((x==k).mean(axis=-1)*(y==k).mean(axis=-1) for k in range(classes))
                return np.divide(p-e, 1-e, out=np.full_like(p, np.nan), where=1-e>0)
            boot = kapp(x[ix],y[ix]); k=float(kapp(x,y)); valid=boot[np.isfinite(boot)]
            scores[name] = {'agreement':agreement(x, y), 'kappa':k if np.isfinite(k) else None,
                            'kappa_ci95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None}
        by[metric] = scores
    return by


def main():
    qd = unique(subset_questions(), 'id'); ret=json.loads((OUT/'retrieval.json').read_text())['rows']; judge=output(OUT/'judge/out.jsonl')
    assert len(qd)==1037 and qd.keys()==ret.keys()
    assert not any(set(q['meetings']) & {'IS1009a','ES2004a','TS3003a','EN2002a'} for q in qd.values())
    ids=list(qd); ans=[i for i in ids if qd[i]['answerable']]; un=[i for i in ids if i not in set(ans)]
    aligned=[i for i in ans if qd[i].get('aligned',True) and any(required_places(qd[i]))]
    def stat(ii,fn):
        return summary([fn(i) for i in ii],[group(qd[i]) for i in ii])
    evidence={}
    for i in aligned:
        h=[Hit(x) for x in ret[i]['hits']]; req=required_places(qd[i]); evidence[i]={}
        for k in (1,5,8,10):
            got=[any(covers(hit,iv) for hit in h[:k] for iv in pl) for pl in req]
            evidence[i][k]=(any(got),all(got))
    res={'n':len(ids),'n_answerable':len(ans),'n_unanswerable':len(un),'retrieval':{},'models':{},'paired':{},'calibration':calibration()}
    for k in (1,5,8,10):
        res['retrieval'][k]={'any':stat(aligned,lambda i:evidence[i][k][0]),'all':stat([i for i in aligned if len(required_places(qd[i]))>1],lambda i:evidence[i][k][1])}
    res['retrieval']['latency_laptop']=latency(list(ret.values()),('embed_s','search_s','rerank_s'))
    expected=set(); correctness={}; faithfulness={}; runs={}
    for model,k,path in configs():
        tag=f'{model}|k{k}'; raw=unique(records(path),'id'); r=per_question(model,k,path,ret,qd)
        assert set(raw)==set(ids)==set(r) and not any(x.get('error') or x['gen_s'] is None for x in raw.values())
        active=[i for i in ids if r[i]['answered']]; aa=[i for i in ans if r[i]['answered']]; ua=[i for i in un if r[i]['answered']]; refused=[i for i in ids if not r[i]['answered']]
        for i in active:
            j=judge[r[i]['key']];expected.add(r[i]['key']);a=qd[i]['answerable']
            assert j['faithfulness'] in (0,1) and (j['correctness'] in (0,1,2) and j['refusal_ok'] is None if a else j['correctness'] is None and j['refusal_ok'] in (0,1)), j
        c={i:judge[r[i]['key']]['correctness']/2 if r[i]['answered'] else 0 for i in ans}; correctness[tag]=c
        f={i:judge[r[i]['key']]['faithfulness'] for i in aa};faithfulness[tag]=f;runs[tag]=r
        ci=[i for i in aligned if r[i]['answered'] and r[i]['n_cites']]; lp=F/'latency'/path.name; lr=unique(records(lp),'id');assert len(lr)==150 and lr.keys()<=raw.keys()
        lrows=[{**lr[i], 'total_s':lr[i]['gen_s']+sum(ret[i][v] for v in ('embed_s','search_s','rerank_s')), 'to_first_token_s':lr[i]['ttft_s']+sum(ret[i][v] for v in ('embed_s','search_s','rerank_s'))} for i in lr]
        aerr=[i for i in aligned if c[i]<1]; multi=[i for i in aligned if len(required_places(qd[i]))>1];
        groups={}
        for source,typ in sorted({(q['source'],q['type']) for q in qd.values()}):
            a_s=[i for i in ans if (qd[i]['source'],qd[i]['type'])==(source,typ)];u_s=[i for i in un if (qd[i]['source'],qd[i]['type'])==(source,typ)];groups[f'{source}/{typ}']={'correctness':stat(a_s,c.get),'refusal_recall':stat(u_s,lambda i:not r[i]['answered'])}
        res['models'][tag]={'correctness':stat(ans,c.get),'fully_correct':stat(ans,lambda i:c[i]==1),'faithfulness':stat(aa,f.get),
            'citation_precision':stat(ci,lambda i:r[i]['cite_prec']),'citation_recall':stat(ci,lambda i:r[i]['cite_rec']),
            'refusal_precision':stat(refused,lambda i:not qd[i]['answerable']),'refusal_recall':stat(un,lambda i:not r[i]['answered']),
            'judge_refusal_ok':stat(un,lambda i:not r[i]['answered'] or bool(judge[r[i]['key']]['refusal_ok'])),
            'decision_accuracy':stat(ids,lambda i:r[i]['answered']==qd[i]['answerable']),
            'valid_json':stat(ids,lambda i:r[i]['valid_json']),'wrong_refusals':len(ans)-len(aa), 'false_answers':len(ua),
            'unsupported_false_answers':sum(not judge[r[i]['key']]['faithfulness'] for i in ua),
            'false_answers_by_source':dict(Counter(qd[i]['source'] for i in ua)),
            'imperfect_aligned_with_any_evidence':sum(evidence[i][k][0] for i in aerr),'imperfect_aligned':len(aerr),
            'multi_all_evidence':stat(multi,lambda i:evidence[i][k][1]),'subgroups':groups,
            'latency_laptop':latency(lrows,('gen_s','ttft_s','total_s','to_first_token_s')),
            'latency_t4':latency(list(raw.values()),('gen_s','ttft_s'))}
    assert expected==set(judge)
    ref='qwen3.5_9b|k5'
    for tag,c in correctness.items():
        if tag==ref: continue
        common=[i for i in ans if i in faithfulness[tag] and i in faithfulness[ref]]
        res['paired'][tag]={'correctness':stat(ans,lambda i:correctness[ref][i]-c[i]),
                            'faithfulness_both_answered':stat(common,lambda i:faithfulness[ref][i]-faithfulness[tag][i]),
                            'refusal_recall':stat(un,lambda i:int(runs[tag][i]['answered'])-int(runs[ref][i]['answered']))}
    t=json.loads((F/'ttfc.json').read_text())['runs'];assert len(t)==13 and all(r['answer_valid_json'] for r in t)
    res['first_chat']={'first_process_trial':t[0], 'warm_process':latency(t[1:],('t_transcript_ready_s','t_search_ready_s','t_first_token_s','t_first_answer_s'))}
    (F/'stage5_scores.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(f'{len(ids)} questions, {len(expected)} main judge verdicts, 100 calibration rows verified')

if __name__=='__main__':
    main()
