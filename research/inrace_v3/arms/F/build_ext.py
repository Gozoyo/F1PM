import pool as P, time, traceback
from multiprocessing import Pool
def j(i):
    try: o = P.extract(i); return i, {k: v for k, v in o.items() if k not in ('pass', 'id')}, len(o['pass']), o['pass'][:, 2].sum()
    except Exception: return i, traceback.format_exc()
if __name__ == '__main__':
    L = P.hist_ids(); print(len(P.H.list_races()), 'hist races', len(L), 'dry ok'); print('dropped', [(z['id'], round(z.get('wet', -1), 2), z.get('ok'), z.get('err')) for z in P.H.list_races() if z['id'] not in L])
    with Pool(5) as p:
        for r in p.imap(j, L + P.Q.races()): print(*r, flush=True)
