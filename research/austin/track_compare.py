"""Part 4.4: Monza v Austin, 2023-2026, descriptive (nothing here feeds the Austin forecasts). Writes track_compare.csv, track_b.json, track_compare.png."""
import sys, json
from pathlib import Path
A = Path(__file__).resolve().parent; sys.path.insert(0, str(A.parent / 'local_model'))
import numpy as np, pandas as pd
import common as C, inrace_mc as M
from blend import newton, stages
RAW = A / 'raw'; NL0 = {('Monza', y): 53 for y in range(2023, 2027)} | {('Austin', y): 56 for y in range(2023, 2027)}; NL0['Monza', 2023] = 51
G0 = M.GRID; HIST = {}
def norm_rc(L): return [dict(r, message=(r['message'] or '').replace('VIRTUAL SAFETY CAR', 'VSC')) for r in L]
JJ0 = M.JJ
M.JJ = lambda p: norm_rc(JJ0(p)) if Path(p).name == 'race_control.json' else JJ0(p)
for c in ('Monza', 'Austin'):
    for y in (2023, 2024, 2025):
        k = f'{y}_{c}'; M.DIR[k] = M.FPDIR[k] = RAW / 'h' / k; M.NLAPS[k] = NL0[c, y]; M.QKEY[k] = 0; HIST[k] = RAW / 'h' / k / 'Q_starting_grid.json'
M.GRID = lambda c: HIST[c] if c in HIST else G0(c)
OLD = dict(Monza='ITA', Austin='UNIS')
def spearman(x, y): rx, ry = pd.Series(x).rank(), pd.Series(y).rank(); return float(np.corrcoef(rx, ry)[0, 1])


def top3_row(grid, res):
    r = [x for x in res if not x.get('dns')]; nums = [x['driver_number'] for x in r]; g = np.array([grid.get(n, len(nums)) for n in nums], float); p = {x['driver_number']: x['position'] for x in r}
    o = [nums.index(n) for n in sorted((n for n in p if isinstance(p[n], int)), key=lambda n: p[n])[:3]]; return g, o


def fit_b(rows, f, b0=0., tau=None):
    ob = stages([-f(g)[:, None] for g, _ in rows], [o for _, o in rows]); lam = 1 / tau ** 2 if tau else 1e-6
    def o(b): F, gr, H = ob(b); d = b - b0; return F + .5 * lam * d @ d, gr + lam * d, H + lam * np.eye(1)
    b = newton(o, np.array([1. if b0 == 0 else b0])); return float(b[0]), float(1 / np.sqrt(o(b)[2][0, 0]))


rows = []; R3 = []
for circ in ('Monza', 'Austin'):
    for y in (2023, 2024, 2025, 2026):
        k = OLD[circ] if y == 2026 else f'{y}_{circ}'; d = M.DIR[k]; X = M.load(k); res = JJ0(d / 'session_result.json'); grid = {x['driver_number']: x['position'] for x in JJ0(M.GRID(k))}
        if y == 2026: qs = C.rawa(f'session_result_{C.ses(k, "Qualifying")["session_key"]}.json')
        else: qs = JJ0(d / 'Q_session_result.json')
        th = M.fit([X]); st = [s for _, s in X['status']]; cl = [x for x in res if isinstance(x['position'], int)]; win = min(cl, key=lambda x: x['position'])['driver_number']
        red = [(a, b) for a, b in M.nongreen(X, M.NINE)]; ng = M.nongreen(X, M.NINE)
        pw = [(p['d'], p['entry'] - 5, p['exit'] + 40) for p in X['pit']]; l1 = max(l['e'] for l in X['laps'] if l['n'] == 1 and l['e'] < M.NINE)
        ovt = JJ0(d / 'overtakes.json') if (d / 'overtakes.json').exists() else []; on = 0
        for o in ovt:
            t = M.ep(o['date'])
            if t <= l1 or any(a <= t <= b for a, b in ng) or any(n in (o['overtaking_driver_number'], o['overtaken_driver_number']) and a <= t <= b for n, a, b in pw): continue
            on += 1
        stops = [p for p in X['pit'] if p['n'] > 1 and p['lane'] <= 60 and M.stat_at(X, p['entry']) != 'RED']; fin = {x['driver_number'] for x in cl}
        q3 = sorted(x['duration'][-1] if isinstance(x['duration'], list) else x['duration'] for x in qs if isinstance(x['position'], int) and x['position'] <= 10 and (x['duration'][-1] if isinstance(x['duration'], list) else x['duration']))
        g1 = [x for x in cl if x['driver_number'] in grid]; sl = th['race_slopes'][k]; seen = {X_['c'] for X_ in X['stints']}
        nd = th['neu_detail']; sc, vs = [z[4] for z in nd if z[3] == 'SC'], [z[4] for z in nd if z[3] == 'VSC']
        row = dict(circuit=circ, year=y, sprint=(RAW / 'h' / k / 'SPRINT_laps.json').exists(), laps=X['NL'], overtakes_api=len(ovt), overtakes_on_track=on, spearman_grid_finish=spearman([grid[x['driver_number']] for x in g1], [x['position'] for x in g1]),
                   pole_won=grid.get(win) == 1, winner_grid=grid.get(win), n_sc=st.count('SC'), n_vsc=st.count('VSC'), n_red=st.count('RED'), pit_loss_green=th['pit_green'], n_green_stops=th['n_green'], pit_loss_sc=float(np.median(sc)) if len(sc) else np.nan, n_sc_stops=len(sc),
                   pit_loss_vsc=float(np.median(vs)) if len(vs) else np.nan, n_vsc_stops=len(vs), mean_stops=sum(p['d'] in fin for p in stops) / len(fin), fuel_s_per_lap=th['fuel'], fuel_se=th['fuel_se'],
                   **{f'deg_race_{c}': sl[i] if c in seen else np.nan for i, c in enumerate(M.COMPS)}, **{f'fp_net_{c}': X['fp']['net'].get(c, (np.nan,))[0] for c in M.COMPS}, **{f'fp_net_se_{c}': X['fp']['net'].get(c, (np.nan, np.nan))[1] for c in M.COMPS}, fp_src='+'.join(X['fp'].get('src', ())), fp_stints=X['fp'].get('n_stints'),
                   quali_spread_top10=q3[-1] - q3[0] if len(q3) > 1 else np.nan, quali_sd_top10=float(np.std(q3)), lap_noise_s=th['sig_e'], start_sd_places=th['sd_start'])
        r3 = top3_row(grid, res); R3.append(r3); print(k, th['neu_detail']); row['b_log_top3_mle'], row['b_log_se'] = fit_b([r3], np.log); rows.append(row); print(circ, y, 'ok', flush=True)
T = pd.DataFrame(rows); T.loc[T.b_log_se > 10, ['b_log_top3_mle', 'b_log_se']] = np.nan  # grid 1-2-3 finished 1-2-3: MLE does not exist

# ---- grid slope b, all circuits 2023-25, empirical-Bayes shrinkage
allr = {}; miss = []
for y in (2023, 2024, 2025):
    S = C.jl(RAW / f'sessions_{y}.json')
    for s in S:
        if s['session_name'] != 'Race' or s.get('is_cancelled'): continue
        q = [x for x in S if x['meeting_key'] == s['meeting_key'] and x['session_name'] == 'Qualifying']; a = RAW / 'g' / f'session_result_{s["session_key"]}.json'
        b = RAW / 'g' / f'starting_grid_{q[0]["session_key"]}.json' if q else None
        if not a.exists() or not b or not b.exists(): miss.append((y, s['circuit_short_name'])); continue
        g, o = top3_row({x['driver_number']: x['position'] for x in C.jl(b)}, C.jl(a))
        if len(o) == 3: allr.setdefault(s['circuit_short_name'], []).append((g, o))
B = dict(n_races=sum(map(len, allr.values())), n_circuits=len(allr), missing=miss)
for nm, f in (('log_grid', np.log), ('linear_grid', lambda g: g - 1)):
    b0, se0 = fit_b([x for v in allr.values() for x in v], f); est = {c: fit_b(v, f, b0, 1e3) for c, v in allr.items()}; bs, ss = np.array([v[0] for v in est.values()]), np.array([v[1] for v in est.values()])
    grid_t = np.linspace(.01, 3 * max(b0, .1), 600); lik = [float((-.5 * np.log(ss ** 2 + t * t) - .5 * (bs - b0) ** 2 / (ss ** 2 + t * t)).sum()) for t in grid_t]; tau = float(grid_t[int(np.argmax(lik))])
    B[nm] = dict(b_all=b0, se_all=se0, tau=tau, circuits={c: dict(n=len(allr[c]), b_mle=est[c][0], se=est[c][1], b_shrunk=fit_b(allr[c], f, b0, tau)[0], se_shrunk=fit_b(allr[c], f, b0, tau)[1]) for c in sorted(allr)})
    print(nm, 'all', round(b0, 3), round(se0, 3), 'tau', round(tau, 3), {c: {k: round(v, 3) for k, v in B[nm]['circuits'][c].items()} for c in ('Monza', 'Austin')}, 'n', B['n_races'], 'missing', miss)
T['b_log_shrunk_to_all'] = [fit_b([r], np.log, B['log_grid']['b_all'], B['log_grid']['tau'])[0] for r in R3]
for c in ('Monza', 'Austin'):
    for k, v in (('b_circuit_2023_25_mle', 'b_mle'), ('b_circuit_2023_25_shrunk', 'b_shrunk')): T.loc[T.circuit == c, k] = B['log_grid']['circuits'][c][v]
T['b_all_circuits_2023_25'] = B['log_grid']['b_all']; T.to_csv(A / 'track_compare.csv', index=False); pd.set_option('display.width', 250); print(T.set_index(['circuit', 'year']).T.to_string())
(A / 'track_b.json').write_text(json.dumps(B, indent=1))

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, MUT, GRID = '#0b0b0b', '#52514e', '#e4e3df'; plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.edgecolor': GRID, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
P = [('overtakes_on_track', 'On-track overtakes (excl. lap 1, pit windows, SC/VSC/red)'), ('spearman_grid_finish', 'Spearman grid to finish (classified)'), ('winner_grid', 'Grid slot of the winner'), ('pit_loss_green', 'Green-flag pit loss (s)'), ('mean_stops', 'Stops per classified car'), ('quali_spread_top10', 'Top-10 qualifying spread (s)'), ('fuel_s_per_lap', 'Fuel effect (s/lap)'), ('deg_race_MEDIUM', 'Medium degradation, race (s/lap)'), ('deg_race_HARD', 'Hard degradation, race (s/lap)')]
fig, ax = plt.subplots(3, 3, figsize=(13, 9))
for a, (k, n) in zip(ax.flat, P):
    for j, (c, col) in enumerate((('Monza', '#2a78d6'), ('Austin', '#eb6834'))):
        z = T[T.circuit == c]; a.bar(z.year + (j - .5) * .36, z[k].astype(float), .34, color=col, label=c)
        for x, v in zip(z.year, z[k].astype(float)):
            if np.isfinite(v): a.annotate(f'{v:.3f}' if abs(v) < .2 else f'{v:.2f}' if abs(v) < 5 else f'{v:.0f}', (x + (j - .5) * .36, v), ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=MUT)
    a.set_title(n, loc='left', fontsize=9); a.set_xticks([2023, 2024, 2025, 2026]); a.grid(axis='y', color=GRID); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False)
ax.flat[0].legend(frameon=False); fig.suptitle('Monza and Austin, 2023-2026', x=.01, ha='left'); fig.tight_layout(); fig.savefig(A / 'track_compare.png', dpi=150)
