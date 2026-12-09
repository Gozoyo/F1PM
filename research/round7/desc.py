"""Track descriptors from earlier seasons only (Part D)."""
from r7 import *
LAPS = load_pkl(CACHE / 'laps.pkl')
NAMES = ['OD', 'pit_loss', 'scvsc', 'deg']


def race_stats():
    """per race: circuit, year, values (None where invalid); dry races with valid lap data only"""
    out = []
    for r in LAPS:
        s = r['stats']; m = r['meta']
        if m['wet'] > .05 or (s['passes'] == 0 and s['n_pit'] == 0) or m['code'] == 'UNIS': continue
        out.append(dict(code=m['code'], circuit=m['circuit'], year=m['year'], laps=r['final'], OD=float(s['passes']), pit_loss=s['pit_loss'] if s['n_pit'] >= 5 else None,
                        scvsc=s['scvsc_per_lap'], sc=s['sc_per_lap'] * r['final'], vsc=(s['scvsc_per_lap'] - s['sc_per_lap']) * r['final'], deg=s['deg'] if s['n_stints'] >= 10 else None))
    return out


RS = race_stats()


def descriptors(circuit, year, k=1.):
    """shrunk (k races) and unshrunk circuit values, earlier seasons only; z-scores vs the earlier-season global mean/sd"""
    E = [z for z in RS if z['year'] < year]
    if not E: return dict(z={n: 0. for n in NAMES}, raw={n: None for n in NAMES}, n={n: 0 for n in NAMES}, glob={n: None for n in NAMES}, sep={n: None for n in NAMES}, shr={n: None for n in NAMES}, sc=None)
    o = dict(z={}, raw={}, n={}, glob={}, sep={}, shr={})
    for n in NAMES:
        g = [z[n] for z in E if z[n] is not None]; c = [z[n] for z in E if z[n] is not None and z['circuit'] == circuit]
        mu, sd = float(np.mean(g)), float(np.std(g)) or 1.
        sep = float(np.mean(c)) if c else None; shr = (len(c) * (sep if c else 0) + k * mu) / (len(c) + k)
        o['z'][n] = (shr - mu) / sd; o['raw'][n] = shr; o['n'][n] = len(c); o['glob'][n] = mu; o['sep'][n] = sep; o['shr'][n] = shr
    C = [z for z in E if z['circuit'] == circuit]
    o['sc'] = dict(sc=sum(z['sc'] for z in C), vsc=sum(z['vsc'] for z in C), laps=sum(z['laps'] for z in C), races=len(C))
    return o


if __name__ == '__main__':
    print(len(RS), 'races with descriptors')
    for c, y in (('Monte Carlo', 2026), ('Monza', 2026), ('Las Vegas', 2026), ('Madring', 2026), ('Sakhir', 2024)):
        d = descriptors(c, y); print(c, y, {n: (round(d['raw'][n], 3) if d['raw'][n] is not None else None, d['n'][n], round(d['z'][n], 2)) for n in NAMES}, d['sc'])
