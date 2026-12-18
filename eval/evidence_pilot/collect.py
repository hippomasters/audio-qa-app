"""Wait for both approved pilot runs, then download and score without model calls."""
from pathlib import Path
import os
import subprocess
import time

P = Path(__file__).resolve().parent
ROOT = P.parents[1]
K = Path.home()/'.local/bin/kaggle'
JOB = 'adityaeh/audioqa-evidence-first-pilot'

def kaggle(*args):
    r = subprocess.run([K,'kernels',*args],text=True,capture_output=True,timeout=180)
    if r.returncode:
        raise RuntimeError((r.stdout+r.stderr)[-900:])
    return r.stdout

for _ in range(120):
    status=kaggle('status',JOB)
    print(status.strip(),flush=True)
    if 'COMPLETE' in status:
        dest=P/'cloud_results';dest.mkdir(exist_ok=True)
        print(kaggle('output',JOB,'-p',dest,'-o'),flush=True)
        break
    if any(x in status for x in ('ERROR','CANCEL')):
        detail=kaggle('logs',JOB)
        (P/'cloud_error.log').write_text(detail)
        raise RuntimeError(f'{status.strip()}; see cloud_error.log')
    time.sleep(45)
else:
    raise TimeoutError('Kaggle run did not complete')

for _ in range(80):
    if (P/'laptop/run_info.json').is_file():
        break
    if 'Traceback' in (P/'laptop.log').read_text():
        raise RuntimeError('Laptop pilot failed; see laptop.log')
    time.sleep(15)
else:
    raise TimeoutError('Laptop run did not complete')

e={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith('AQA_')}
subprocess.run([ROOT/'.venv/bin/python',P/'score.py'],cwd=ROOT,env=e,check=True)
print('PILOT_SCORED',flush=True)
