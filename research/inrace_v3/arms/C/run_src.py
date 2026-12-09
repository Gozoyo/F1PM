"""python -X utf8 run_src.py A[:variant] [procs] -> evaluates with that model source into arms/C_<src>/ (needs arms/<A>/preds.pkl)"""
import os, sys; from pathlib import Path
H = Path(__file__).resolve().parent
if __name__ == '__main__':
    src = sys.argv[1]; out = H.parent / ('C_' + src.replace(':', '_')); os.environ['C_SRC'] = src; os.environ['C_OUT'] = str(out)
    sys.path.insert(0, str(H)); import method as m; import evaluate as E; from multiprocessing import Pool
    ev = m.Q.races(); jobs = [(str(H), [x for x in ev if x != c], c) for c in ev]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as p: res = dict(p.imap_unordered(E._one, jobs))
    E.evaluate({v: {c: res[c][v] for c in ev} for v in m.VARIANTS}, out, dict(src=src))
