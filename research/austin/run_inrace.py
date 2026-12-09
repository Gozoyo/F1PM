"""Austin in-race v2. Parameters refit on all dry races before Austin with race data; Benter/delta weights on leave-one-race-out predictions of those races.
Nothing is fitted on Austin. Wet-race rule fixed before scoring: races with >5% INTERMEDIATE/WET stints are excluded (the model has no wet tyre)."""
import sys, json, pickle
from pathlib import Path
A = Path(__file__).resolve().parent; sys.path.insert(0, str(A.parent / 'local_model'))
import inrace_runs as I, inrace_mc as M, common as C
from multiprocessing import Pool
PRE = [c for c in I.ORDER if c != 'UNIS']; assert all(C.RACE_START[c] + 3 * 3600 < C.T0['UNIS'] for c in PRE)


def wet(c):
    s = M.JJ(M.DIR[c] / 'stints.json'); return sum(x['compound'] in ('INTERMEDIATE', 'WET') for x in s) / len(s) > .05


if __name__ == '__main__':
    W = [c for c in PRE if wet(c)]; TR = tuple(c for c in PRE if c not in W); print('train', TR, 'wet excluded', W, flush=True)
    jobs = [('UNIS', TR, True), ('UNIS', tuple(PRE), True)] + [(c, tuple(x for x in TR if x != c), True) for c in TR]
    with Pool(9) as p: PR = dict(p.imap_unordered(I.job, jobs, chunksize=1))
    (A / 'preds.pkl').write_bytes(pickle.dumps(dict(PR=PR, TR=TR, PRE=PRE, wet=W)))
