"""Collect completed Stage 5 Kaggle jobs, without mixing laptop outputs."""
import json, subprocess, time
from pathlib import Path
base = Path(__file__).resolve().parent
cli = Path.home()/'.local/bin/kaggle'

def call(*args):
    p = subprocess.run([cli,'kernels',*args], text=True,capture_output=True,timeout=300)
    msg = p.stdout+p.stderr
    if p.returncode or '429' in msg and 'Too Many Requests' in msg:
        raise RuntimeError(msg[-350:])
    return msg

def collect(job):
    name = 'adityaeh/audioqa-stage5-'+job
    status = call('status',name).strip()
    if 'RUNNING' in status or 'QUEUED' in status or 'PENDING' in status:
        return False
    if 'COMPLETE' not in status:
        raise RuntimeError(status)
    dst = base/'outputs'/job
    dst.mkdir(parents=True,exist_ok=True)
    call('output', name,'-p',str(dst),'-o')
    judge = job.startswith('judge')
    src = base/('judge_data/judge_items_'+job[-1]+'.jsonl' if judge else 'data/inputs.jsonl')
    def rows(path):
        return [json.loads(line) for line in path.open()]
    key = 'cid' if judge else 'id'
    expected = {r[key]:r['id'] for r in rows(src)}
    info = json.loads((dst/'run_info.json').read_text())
    groups = {'judge': ['judge_gemma.jsonl']} if judge else ({'k8':['gen_qwen3.5_9b_k8_part0.jsonl','gen_qwen3.5_9b_k8_part1.jsonl']} if job=='gen-k8' else {'k5':['gen_qwen3.5_9b_k5.jsonl'],'ministral':['gen_ministral-3_8b_k5.jsonl']})
    for tag,files in groups.items():
        data = [r for f in files for r in rows(dst/f)]
        bad = sum(bool(r.get('error')) or (not isinstance(r.get('parsed'),dict) if judge else r.get('gen_s') is None) for r in data)
        if len(data)!=len(expected) or {r[key]:r['id'] for r in data}!=expected or bad:
            raise ValueError((job,tag,len(data),len(expected),bad))
        print(job,tag,len(data),'verified', info.get('digests',''),flush=True)
    return True

if __name__=='__main__':
    pending = ['judge-gemma-s0','judge-gemma-s1','gen','gen-k8']
    for _ in range(480):
        pushed = (base/'push.log').read_text()
        for job in pending.copy():
            if job.startswith('gen') and ('kernel'+('_k8' if job=='gen-k8' else '')+': Kernel version') not in pushed:
                continue
            if collect(job):
                pending.remove(job)
        if not pending:
            print('COLLECTION_COMPLETE',flush=True)
            break
        time.sleep(90)
    else:
        raise TimeoutError(pending)
