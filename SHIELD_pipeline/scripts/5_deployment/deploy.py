"""Cost of the complete online path, one flow at a time and in micro-batches. usage: deploy.py <ds> <cpu|cuda> [n]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import os, sys, time, json, resource, numpy as np
from sklearn.metrics import f1_score
import torch
n, dev = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
os.environ['SHIELD_DEV'] = dev
import anal, infer, systems as Y, online, context, models
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
assert os.path.exists(paths.FROZEN); rss = lambda: int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e6
D = infer.Deployed(n); r = D.run; K = Y.F['K']; keys = Y.keys(r, Y.F['pool'], K); X, ts = D.d.X[r.te], D.d.ts[r.te]
rss0 = rss(); [D.load(k) for q in keys.values() for k in q]; rss1 = rss()
size = sum(os.path.getsize(D.dir + '%s__%s__%s.%s' % (k + (('pt',) if k[1].startswith('W') else ('model',)))) for q in keys.values() for k in q) / 1e6
need = set(k[1] for q in keys.values() for k in q); out = dict(ds=n, device=dev, threads=torch.get_num_threads(), experts=sum(len(q) for q in keys.values()), model_MB=size, rss_base_MB=rss0, rss_loaded_MB=rss1)
# --- equivalence of the incremental context with the batch context
s = online.Stream(D.cfg); g = context.stream_gaps(ts); gid = context.segment(g, D.cfg); d = context.descriptors(g, gid, D.cfg); q = [s.push(t) for t in ts]
out['segments_equal'] = bool(np.array_equal(np.cumsum([a[0] for a in q]) - 1, gid)); out['descriptor_max_diff'] = float(np.abs(np.array([a[1] for a in q]) - d).max())
# --- micro-batches: the same code as the accuracy experiments
if dev == 'cuda': torch.cuda.reset_peak_memory_stats()
ref, _ = D.predict(keys, X, ts, Y.F['method'], Y.F['routing'], Y.F['rel'], **(Y.F['mi'] if Y.F['method'] == 'MI' else {}))
out['batch'] = {}
for b in (64, 256, 1024):
    t = []
    for i in range(0, min(len(X), 4096) - b + 1, b):
        t0 = time.perf_counter(); D.predict(keys, X[i:i + b], ts[i:i + b], Y.F['method'], Y.F['routing'], Y.F['rel'], **(Y.F['mi'] if Y.F['method'] == 'MI' else {})); t.append(time.perf_counter() - t0)
    t = t[1:] if len(t) > 2 else t; out['batch'][b] = dict(ms_per_batch=1e3 * float(np.median(t)), flows_per_s=b / float(np.median(t)))
if dev == 'cuda': out['gpu_peak_MB'] = torch.cuda.max_memory_allocated() / 1e6
# --- one flow at a time
D.med_full = D.med; O = online.OnlineShield(D, keys, Y.F['method'], Y.F['mi'], Y.F['rel'], Y.F['routing'], dev); L, T = [], []
for i in range(min(N, len(X))): a, t = O.step(X[i], ts[i]); L.append(a); T.append(t)
T = 1e3 * np.array(T)[50:]; L = np.array(L, object); nm = ['context', 'gru', 'window', 'L1', 'L2+L3', 'fusion', 'total']
out['online_ms'] = {a: [float(np.percentile(T[:, i], p)) for p in (50, 95, 99)] + [float(T[:, i].mean())] for i, a in enumerate(nm)}; out['online_flows_per_s'] = 1e3 / float(T[:, -1].mean())
ben = L[50:] == D.d.benign; out['online_ms_benign_exit'] = float(np.median(T[ben, -1])) if ben.any() else None; out['online_ms_attack'] = float(np.median(T[~ben, -1])) if (~ben).any() else None
out['online_vs_batch_agreement'] = float((L == ref[:len(L)]).mean()); out['rss_peak_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
dur = D.d.X[r.te][:, [i for i, f in enumerate(D.d.feats) if f.replace(' ', '_') == 'Flow_Duration'][0]] / 1e6; out['flow_duration_s'] = {str(p): float(np.percentile(dur, p)) for p in (50, 90, 95, 99, 100)}
json.dump(out, open(paths.RESULTS + 'deployment/deploy_%s_%s.json' % (n, dev), 'w'), indent=1); print(json.dumps(out, indent=1))
