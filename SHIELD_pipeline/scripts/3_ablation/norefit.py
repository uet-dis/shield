"""Neural baselines with and without the final refit on the whole training partition (every stored run). The refit rule was fixed on expanding-window folds 2-3
for all models together; this script shows what it does to each neural baseline. -> results/norefit.json"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import glob, numpy as np, anal, os, json, systems as Y
out = {}
for d in ("cic", "dnp3", "iec"):
    D = anal.ds(d)
    for p in ("main", "ew", "ewx", "random"):
        for l in ("MLP", "TabNet", "FTT") + tuple(Y.SEQ):
            v = 'S' if l in ("MLP", "TabNet", "FTT") else 'W%d' % Y.SEQWIN[d][l]; o = []
            for f in sorted(glob.glob(anal.CACHE + "%s/%s/f*_s*/FLAT__%s__%s.npz" % (d, p, v, l))):
                b = os.path.basename(os.path.dirname(f)); z = np.load(f); te = np.load(os.path.dirname(f) + "/meta.npz")["te"]; s = lambda a: anal.metrics(D.y[te], z["classes"][a.argmax(1)].astype(object), D.benign)["f1"]
                if p == 'random' and b != 'f0_s42': continue
                o.append((b, s(z["test"]), s(z["test_norefit"]) if "test_norefit" in z else None))
            if o:
                q = [x[2] for x in o if x[2] is not None]; out['%s|%s|%s' % (d, p, l)] = dict(runs=[x[0] for x in o], refit=[x[1] for x in o], norefit=[x[2] for x in o], mean_refit=float(np.mean([x[1] for x in o])), mean_norefit=float(np.mean(q)) if q else None)
                print("%-5s %-6s %-9s n=%d refit %.1f (%s) | no refit %s (%s)" % (d, p, l, len(o), np.mean([x[1] for x in o]), " ".join("%.1f" % x[1] for x in o), '%.1f' % np.mean(q) if q else '-', " ".join("%.1f" % x for x in q)))
json.dump(out, open(paths.RESULTS + 'ablation/norefit.json', 'w'), indent=1)
