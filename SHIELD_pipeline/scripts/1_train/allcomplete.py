import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import systems as Y
miss = [(d, p, f, s) for d in ('cic', 'dnp3', 'iec') for p, L in (('main', [(0, s) for s in range(42, 47)]), ('ew', [(f, 42) for f in range(1, 6)]), ('ewx', [(f, 42) for f in range(1, 6)] if d == 'cic' else []), ('random', [(0, 42)])) for f, s in L if not Y.complete(Y.run_dir(d, p, f, s), d)]
print(len(miss), miss); raise SystemExit(len(miss) > 0)
