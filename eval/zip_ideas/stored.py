"""Idea 5: what the stored development runs say about labels, prompts and presence penalty 0 (no model).

python eval/zip_ideas/stored.py <answer_v2 folder with runs and score.py>
"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import score as S
Q = S.questions(); J = {(r['id'], r['sig']): r['scores'] for r in S.lines(S.RUNS / 'judge.jsonl')}
ROLE = re.compile(r'project manager|\bPM\b|marketing|industrial design|user interface|interface design|\bUI\b', re.I)
rec = lambda i, r: len(S.stems(Q[i]['answer']) & S.stems(r['answer'])) / max(1, len(S.stems(Q[i]['answer'])))
g = lambda ids: [S.group(Q[i]) for i in ids]
held = set(json.load(open(S.OLD / 'refusalconfirm/data/lever_manifest.json'))['ids'])
def compare(name, ids, rows, a, b):
    ids = [i for i in ids if (i, a) in rows and (i, b) in rows]; assert not held & set(ids)
    A = [i for i in ids if Q[i]['answerable']]; U = [i for i in ids if not Q[i]['answerable']]
    x = lambda i, n: rows[i, n]
    print(f'\n{name}: {a} -> {b}, answerable {len(A)}, unanswerable {len(U)}')
    def line(t, f, s):
        if s:
            p = S.paired([f(i, a) for i in s], [f(i, b) for i in s], g(s)); print(f"   {t:34s} {100 * p['base']:5.1f} -> {S.show(p)} +{p['gained']} -{p['lost']} n={p['n']}{' (n < 30)' if p['n'] < 30 else ''}")
    line('overlap with reference', lambda i, n: rec(i, x(i, n)), A)
    line('wrong refusals', lambda i, n: float(not x(i, n)['answered']), A)
    line('right refusals', lambda i, n: float(not x(i, n)['answered']), U)
    R = [i for i in A if ROLE.search(Q[i]['question'])]
    line('overlap, question names a role', lambda i, n: rec(i, x(i, n)), R); line('wrong refusals, names a role', lambda i, n: float(not x(i, n)['answered']), R)
    ok = lambda i, n: not x(i, n)['answered'] or (i, S.signature(x(i, n))) in J
    AM = [i for i in A if ok(i, a) and ok(i, b)]; UM = [i for i in U if ok(i, a) and ok(i, b)]
    if len(AM) > .9 * len(A):
        sc = lambda i, n: J[i, S.signature(x(i, n))]; cor = lambda i, n: sc(i, n)[0] / 2 if x(i, n)['answered'] else 0.0
        line('GPT correctness', cor, AM); both = [i for i in AM if x(i, a)['answered'] and x(i, b)['answered']]
        line('GPT full citation support', lambda i, n: float(sc(i, n)[1]), both); line('GPT unanswerable handled', lambda i, n: float(not x(i, n)['answered'] or sc(i, n)[2] == 1), UM)
    else: print(f'   GPT marks for both: {len(AM)} of {len(A)}')
ids, rows, _ = S.load('roles5')
compare('labels, 300 dev', ids, rows, 'base', 'k5_names'); compare('labels, 300 dev', ids, rows, 'base', 'k5_roles'); compare('control', ids, rows, 'base', 'k5_same')
ids, rows, _ = S.load('screen1'); print(sorted({a for _, a in rows}))
compare('new prompt (states, not notes), 5 passages', ids, rows, 'base', 'qwen_k5_v2')
compare('presence penalty 0 (repeat penalty 1), 300 dev', ids, rows, 'base', 'pp0_r1')
dev = json.load(open(S.OLD / 'levers/data/lever_manifest.json'))['ids']; R = {}
for n in (0, 1):
    for r in S.lines(S.OLD / f'refusal/cloud/settings-{n}.jsonl'):
        R[r['id'], r['arm']] = {'answered': r['answerable'], 'answer': r['answer'] if r['answerable'] else '', 'cited': [{'text': c['text']} for c in r['cited']]}
for a in ('pp0', 'pp0_r1', 'pp0_r2'): compare('settings, 575 dev', dev, R, 'base', a)
for run, arm in (('combo2', 'mix1'), ('combo2', 'mix2'), ('combo3', 'mixr1')):
    i2, r2, _ = S.load(run); compare(run, i2, r2, 'base', arm)
A = [i for i in dev if Q[i]['answerable']]
def two(t, sel, f):
    a = [i for i in sel if ROLE.search(Q[i]['question'])]; b = [i for i in sel if not ROLE.search(Q[i]['question'])]
    names, _ = np.unique(g(sel), return_inverse=True); by = {n: ([f(i) for i in a if S.group(Q[i]) == n], [f(i) for i in b if S.group(Q[i]) == n]) for n in names}
    rng = np.random.default_rng(115); d = []
    for _ in range(4000):
        k = [by[names[j]] for j in rng.integers(0, len(names), len(names))]; u, v = sum((x[0] for x in k), []), sum((x[1] for x in k), [])
        if u and v: d.append(np.mean(u) - np.mean(v))
    print(f"{t}: role {100 * np.mean([f(i) for i in a]):.1f} (n={len(a)}), no role {100 * np.mean([f(i) for i in b]):.1f} (n={len(b)}), difference {100 * (np.mean([f(i) for i in a]) - np.mean([f(i) for i in b])):+.1f} [{100 * np.quantile(d, .025):+.1f}, {100 * np.quantile(d, .975):+.1f}]")
print()
ids, rows, _ = S.load('screen1'); d3 = [i for i in ids if Q[i]['answerable'] and Q[i]['meetings'] and Q[i]['meetings'][0][:2] in ('ES', 'IS', 'TS')]
two('role questions, role-play meetings, GPT correctness, 300 dev', d3, lambda i: J[i, S.signature(rows[i, 'base'])][0] / 2 if rows[i, 'base']['answered'] else 0.0)
two('  same, wrong refusals', d3, lambda i: float(not rows[i, 'base']['answered']))
Ap = [i for i in A if Q[i]['meetings'] and Q[i]['meetings'][0][:2] in ('ES', 'IS', 'TS')]
two('role questions, 575 dev, wrong refusals', Ap, lambda i: float(not R[i, 'base']['answered']))
print('base unanswerable answered: dev300', sum(rows[i, 'base']['answered'] for i in ids if not Q[i]['answerable']), 'dev575', sum(R[i, 'base']['answered'] for i in dev if not Q[i]['answerable']))
print('checklap speed', [json.loads(l) for l in open(S.RUNS / 'checklap/speed.jsonl')][:2])
