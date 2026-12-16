"""usage: show.py <protocols> [systems regex]  -> acc/f1/bfar, mean over the stored runs of each dataset"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import json, sys, re, numpy as np
S = json.load(open(paths.RESULTS + 'main/scores.json')); pr = sys.argv[1].split(','); rx = re.compile(sys.argv[2] if len(sys.argv) > 2 else '.')
cols = [(n, p) for n in ('cic', 'dnp3', 'iec') for p in pr]; R = {c: [v for k, v in S.items() if k.split('|')[0] == c[0] and k.split('|')[1] == c[1]] for c in cols}; cols = [c for c in cols if R[c]]
print('%-22s' % 'system' + ''.join('%-25s' % ('%s %s n=%d' % (c[0], c[1], len(R[c]))) for c in cols)); names = [k for k in R[cols[0]][0] if k[0] != '_' and rx.search(k)]
for s in names:
    line = '%-22s' % s
    for c in cols:
        v = [r[s] for r in R[c] if s in r]; line += '%-25s' % (('%5.2f %5.2f±%-4.1f b%5.2f' % (np.mean([x['acc'] for x in v]), np.mean([x['f1'] for x in v]), np.std([x['f1'] for x in v], ddof=1) if len(v) > 1 else 0, np.mean([x['bfar'] for x in v]))) if v else '-')
    print(line)
