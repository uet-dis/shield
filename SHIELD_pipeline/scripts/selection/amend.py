"""Rules A and B: view selection and refit policy, decided on expanding-window folds 1-3 only.
Their test blocks lie inside the training partition of MAIN (checked below)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
import anal, systems as Y, data, numpy as np, json, os, sys
DS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['dnp3', 'iec', 'cic']; out = {}
def complete(dr, name):
    for p in anal.probs_of(name):
        if p == 'FLAT': continue
        for v in ('S', 'TE'):
            for l in anal.LEARNERS:
                if l in Y.F['exclude'] and (p, v) != ('FLAT', 'S'): continue
                if not os.path.exists(dr + '%s__%s__%s.npz' % (p, v, l)): return False
        for l in Y.SEQ:
            if not os.path.exists(dr + '%s__%s__%s.npz' % (p, Y.Q(), l)): return False
    return True
def main():
    for n in DS:
        d = anal.ds(n); M = set(data.split_main(d)[0])
        for f in (1, 2, 3):
            te = data.split_ew(d, f)[1]; assert len(set(te) - M) == 0, (n, f, len(set(te) - M))
            dr = anal.CACHE + '%s/ew/f%d_s42/' % (n, f)
            if not complete(dr, n): print('incomplete', n, f); continue
            for pol in ('refit', 'none', 'mean'):
                r = anal.Run(n, 'ew', f, 42, refit=pol)
                for pool in ('S', 'S+TE', 'S+TE+Q', 'S+Q', 'TE'):
                    for m in ('HV', 'SV', 'MI'): out['%s|%d|%s|%s|%s' % (n, f, pol, pool, m)] = r.score(Y.hier(r, pool, Y.F['K'], m))['f1']
                for v in ('S', 'TE', 'Q'): out['%s|%d|%s|%s|single' % (n, f, pol, v)] = r.score(Y.hier(r, v, 1, 'SV'))['f1']
    json.dump(out, open(paths.RESULTS + 'selection/amend.json', 'w'), indent=1)
    g = lambda n, pol, pool, m: [out.get('%s|%d|%s|%s|%s' % (n, f, pol, pool, m), np.nan) for f in (1, 2, 3)]
    for n in DS:
        print('==', n)
        for pol in ('refit', 'none', 'mean'):
            for pool in ('S', 'S+TE', 'S+TE+Q', 'S+Q', 'TE'):
                print('  %-6s %-7s ' % (pol, pool) + ' | '.join('%s %s mean %.2f' % (m, ' '.join('%.2f' % x for x in g(n, pol, pool, m)), np.nanmean(g(n, pol, pool, m))) for m in ('HV', 'SV', 'MI')))
            print('  %-6s single  ' % pol + ' | '.join('%s %s mean %.2f' % (v, ' '.join('%.2f' % x for x in g(n, pol, v, 'single')), np.nanmean(g(n, pol, v, 'single'))) for v in ('S', 'TE', 'Q')))


if __name__ == '__main__': main()
