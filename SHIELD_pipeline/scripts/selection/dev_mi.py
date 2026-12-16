import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shield')); import paths  # library: SHIELD_pipeline/shield
# MI parameters and reliability signal. ONLY inner-validation scores of MAIN / seed 42 (reliability is cross-fitted).
import anal, systems as Y, numpy as np, sys, itertools
N = sys.argv[1].split(','); V = sys.argv[2] if len(sys.argv) > 2 else 'S+TE+Q'; R = {n: anal.Run(n) for n in N}; f = lambda r, p: r.score(p, 'val')['f1']
for K in (3, 5, 7, 9):
    sv = [f(R[n], Y.hier(R[n], V, K, 'SV', 'val')) for n in N]; hv = [f(R[n], Y.hier(R[n], V, K, 'HV', 'val')) for n in N]; print('K%d SV' % K, np.round(sv, 2), round(np.mean(sv), 2), '| HV', np.round(hv, 2), round(np.mean(hv), 2)); Z = []
    for (a, b, g), T, lam, rel in itertools.product([(.4, .4, .2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.2, .2, .6), (.5, .5, 0), (.33, .33, .34), (.2, .6, .2), (.6, .2, .2), (0, .5, .5)], (.02, .05, .1, .2, .5), (0, .85), ('cls', 'f1')):
        q = [f(R[n], Y.hier(R[n], V, K, 'MI', 'val', rel=rel, a=a, b=b, g=g, T=T, lam=lam)) for n in N]; Z.append((np.mean(q), q, (a, b, g), T, lam, rel))
    d = [z for z in Z if z[2:] == ((.4, .4, .2), .1, .85, 'cls')][0]; print('   paper defaults', np.round(d[1], 2), round(d[0], 2)); Z.sort(key=lambda z: -z[0])
    for z in Z[:6]: print('   ', round(z[0], 2), np.round(z[1], 2), z[2:])
    print('    spread over the grid: min %.2f median %.2f max %.2f' % (Z[-1][0], np.median([z[0] for z in Z]), Z[0][0]), flush=True)
