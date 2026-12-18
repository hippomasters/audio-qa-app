"""Matched two-arm pilot. Runs on Kaggle or under the laptop fan wrapper."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

MODEL = 'qwen3.5:9b'
DIGEST = '56671c2ab938'


def get(port, endpoint):
    with urlopen(f'http://127.0.0.1:{port}/api/{endpoint}', timeout=10) as r:
        return json.load(r)


def pull_and_serve(out):
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).splitlines()
    if not gpu or len(gpu)>2 or any('T4' not in g for g in gpu):
        raise RuntimeError(f'Expected one or two T4 GPUs, got {gpu}')
    os.environ['PATH'] = '/usr/local/bin:' + os.environ['PATH']
    subprocess.run(['apt-get','update','-qq'],check=True)
    subprocess.run(['apt-get','install','-y','-qq','zstd','pciutils'],check=True)
    installer = Path('/tmp/aqa-install-ollama.sh')
    subprocess.run(['curl','-fsSL','https://ollama.com/install.sh','-o',str(installer)],check=True)
    subprocess.run(['sh',str(installer)],check=True)
    ports = [11434+i for i in range(len(gpu))]
    for i, port in enumerate(ports):
        env = dict(os.environ, OLLAMA_HOST=f'127.0.0.1:{port}', CUDA_VISIBLE_DEVICES=str(i), OLLAMA_NUM_PARALLEL='1')
        with (out/f'ollama-{i}.log').open('w') as f:
            subprocess.Popen(['ollama','serve'],env=env,stdout=f,stderr=subprocess.STDOUT)
        for _ in range(40):
            try:
                get(port,'version'); break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError(f'Ollama did not start on {port}')
    subprocess.run(['ollama','pull',MODEL],env=dict(os.environ,OLLAMA_HOST=f'127.0.0.1:{ports[0]}'),check=True)
    return ports, gpu


def run_lane(data, out, rows, port, local):
    from answer import OllamaLLM, generate_answer
    tags = {r['name']:r['digest'] for r in get(port,'tags')['models']}
    if not tags.get(MODEL,'').startswith(DIGEST):
        raise RuntimeError(f'Unexpected version of {MODEL}')
    llm = OllamaLLM(model=MODEL, host=f'http://127.0.0.1:{port}')
    llm.generate('Reply OK.','Ready?',None)
    running = next(x for x in get(port,'ps')['models'] if x['name']==MODEL)
    met = {'version':get(port,'version')['version'],'digest':tags[MODEL],
           'gpu_share':running['size_vram']/running['size']}
    try:
        if local:
            import thermal
        with (out/f'predictions-{port}.jsonl').open('x') as f:
            for j,(i,r) in enumerate(rows):
                if local:
                    thermal.guard()
                hits = [SimpleNamespace(**h) for h in r['hits']]
                for arm in ((False,True) if j%2==0 else (True,False)):
                    raw,res=generate_answer(llm,r['question'],hits,evidence_first=arm)
                    if res.ttft_s is None:
                        raise RuntimeError(f'No generation for {r["id"]}, {arm}')
                    f.write(json.dumps({'id':r['id'],'arm':'evidence_first' if arm else 'baseline','raw':raw,
                        'ttft_s':res.ttft_s,'gen_s':res.total_s,'prompt_tokens':res.prompt_tokens,'output_tokens':res.output_tokens})+'\n');f.flush()
                if i%10==0:
                    print(port,i,r['id'],flush=True)
    finally:
        llm.unload()
    return met


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--local-data',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--subset',type=int,default=60);args=ap.parse_args()
    local=args.local_data is not None
    data=args.local_data if local else next(Path('/kaggle/input').rglob('dev_inputs.jsonl')).parent
    out=args.out if local else Path('/kaggle/working');out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(data.resolve()))
    rows=[json.loads(l) for l in (data/'dev_inputs.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['id'] for r in rows})==119
    rows=sorted(rows,key=lambda r:hashlib.sha256(('evidence-pilot-v1:'+r['id']).encode()).digest())
    if local:
        sys.path.append(str(Path(__file__).resolve().parents[2]))
        if get(11434,'ps')['models']:
            raise RuntimeError('A model is already loaded; not starting the laptop probe')
        ports,gpu=[11434],['laptop'];rows=rows[:args.subset]
    else:
        ports,gpu=pull_and_serve(out)
    indexed=list(enumerate(rows))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ports)) as ex:
        futures=[ex.submit(run_lane,data,out,indexed[i::len(ports)],port,local) for i,port in enumerate(ports)]
        details=[f.result() for f in futures]
    got=[(r['id'],r['arm']) for port in ports for r in map(json.loads,(out/f'predictions-{port}.jsonl').read_text().splitlines())]
    expected={(r['id'],a) for r in rows for a in ('baseline','evidence_first')}
    assert len(got)==len(expected) and set(got)==expected
    (out/'run_info.json').write_text(json.dumps({'rows':len(rows),'predictions':len(got),'gpu':gpu,'details':details,
        'inputs_sha256':hashlib.sha256((data/'dev_inputs.jsonl').read_bytes()).hexdigest(),
        'answer_sha256':hashlib.sha256((data/'answer.py').read_bytes()).hexdigest()},indent=2)+'\n')
    print('PILOT_COMPLETE',len(got),flush=True)


if __name__=='__main__':
    main()
