"""Pack only existing Stage 4 development passages for the refusal pilot."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'eval'))
from answer_eval import subset_questions

base = ROOT / 'eval/results/answer'
ret = json.loads((base / 'retrieval.json').read_text())['rows']
qs = subset_questions()
assert len(qs) == 119 and len({q['id'] for q in qs}) == 119
assert sum(not q['answerable'] for q in qs) == 28
holdout = {json.loads(l)['id'] for l in (ROOT / 'eval/kaggle_gen/data/inputs.jsonl').read_text().splitlines()}
assert not holdout & {q['id'] for q in qs}
dest = Path(__file__).parent / 'cloud_data'
dest.mkdir(exist_ok=True)
with (dest/'dev_inputs.jsonl').open('w') as f:
    for q in sorted(qs, key=lambda x: x['id']):
        f.write(json.dumps({'id': q['id'], 'question': q['question'],
                            'hits': ret[q['id']]['hits'][:5],
                            'scope': ret[q['id']]['scope']}) + '\n')
assert (dest/'dev_inputs.jsonl').read_bytes() == (ROOT/'eval/evidence_pilot/cloud_data/dev_inputs.jsonl').read_bytes()
shutil.copyfile(ROOT/'audioqa/answer.py', dest/'answer.py')
(dest/'dataset-metadata.json').write_text(json.dumps({'title':'audioqa turn ID pilot inputs',
    'id':'adityaeh/audioqa-turn-id-pilot-inputs','licenses':[{'name':'other'}]}, indent=2))
for p in (dest/'dev_inputs.jsonl', dest/'answer.py'):
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
print(f'Pilot: {len(qs)} development questions (28 unanswerable); no overlap with final question IDs.')
