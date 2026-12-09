"""Reproduce the final system (model v12) and every number in the paper from the bundled data.

    python run_final.py            # full chain: in-race stack, pre-race, decisions, paper experiments, figures
    python run_final.py --quick    # skip the slow paper experiments (forgetting sweep, gates)
    python run_final.py --demo 2025_Lusail   # print the lap-by-lap forecasts and in-race decisions for one test race

Every step is an unchanged research script; each writes only inside its own folder (write guard). The pre-race models
are refit from the bundled OpenF1 weekend table. The in-race layer starts from bundled intermediate caches (lap tables, Kalshi
minute panels), and the Monte Carlo simulations (round12/mc25.py, mc26.py) are not rerun: the simulator needs the raw
lap/tyre histories (~0.5 GB of OpenF1 pulls) that are not in this repository. See ARCHITECTURE.md."""
import json, subprocess, sys, time, pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent; R = ROOT / 'research'
STEPS = [
    ('A1/A3 features + A5 pre-race DF4 (rolling, from the OpenF1 weekend table)', 'round2/form', 'run.py'),
    ('A5 pre-race: random forest and baselines (rolling)', 'round8', 'prerace.py'),
    ('A5 in-race: race-data survival as of each race, within-season rows', 'round11', 'in11.py'),
    ('A5 pre-race: DF4 + RF + Kalshi pool, weight surface, nested weights', 'round12', 'prerace12.py'),
    ('A7 Decision Model 1 (pre-race)', 'round12', 'dec_pre12.py'),
    ('A5 in-race: calibrated de-vig, phase-wise fusion (ridge to market)', 'round12', 'in12.py'),
    ('A5 in-race: online phase experts (MoE)', 'round12', 'px12.py'),
    ('Evaluation + A7 Decision Model 2 (in-race)', 'round12', 'eval12.py'),
    ('Small-sample remedies (1-SE ridge, ramp-up, hurdle)', 'round12', 'adapt12.py'),
    ('Paper exp: baselines + favourite-longshot bias', 'paper/exp', 'extra.py'),
    ('Paper exp: consistency gates x Kelly, time x price', 'paper/exp', 'gates.py'),
    ('Paper exp: DF4 forgetting factor', 'paper/exp', 'forget.py'),
    ('Paper figures', 'paper', 'make_figs.py'),
]
SLOW = {'forget.py', 'gates.py'}


def headline():
    j = lambda p: json.loads((R / p).read_text(encoding='utf8'))
    out = {}
    try:
        P = j('round12/prerace12.json'); out['pre-race pool .25/.25/.5, log loss (46 races)'] = round(P['46']['surface']['prior_ll'], 4)
    except Exception as e: out['pre-race'] = f'n/a ({e})'
    try:
        S = j('round12/results12.json')['scores']['pooled']['vs_mkt']
        for k, nm in (('P_RC0', 'calibrated de-vig'), ('P_R', 'race survival'), ('P_MC', 'Monte Carlo'), ('P_S_ph', 'phase fusion'), ('P_PX5', 'phase experts')):
            out[f'in-race {nm} minus market (28 races)'] = round(S[k]['mean'], 4)
    except Exception as e: out['in-race'] = f'n/a ({e})'
    try:
        D = j('round12/dec_pre12.json'); out['Decision Model 1 $/race (36 races)'] = round(D['nested']['slip0']['pnl_per_race']['mean'], 3)
    except Exception as e: out['DM1'] = f'n/a ({e})'
    try:
        G = j('paper/exp/gates.json')['gates']
        for g in ('none', 'agree_MC', 'agree_RMC'): out[f'Decision Model 2 gate={g} $/race'] = round(G[g]['flat $10|slip0']['pnl_per_race']['mean'], 3)
    except Exception as e: out['DM2'] = f'n/a ({e})'
    return out


def demo(code):
    sys.path.insert(0, str(R / 'round12'))
    Z = pickle.loads((R / 'round12' / 'cache' / 'in12x.pkl').read_bytes()); rows = Z['ROWS'].get(code)
    if rows is None: print('test races:', ', '.join(sorted(Z['ROWS']))); return
    print(f'{code}: P(current leader wins) by lap   y = leader went on to win')
    print(f'{"lap":>4} {"prog":>5} {"leader":>6} {"market":>7} {"RC0":>6} {"race":>6} {"MC":>6} {"fusion":>7} {"experts":>7}  y')
    for o in rows:
        print(f'{o["n"]:4d} {o["f"]:5.2f} {o["j"]:>6} {o["p"]:7.3f} {o["P_RC0"]:6.3f} {o["P_R"]:6.3f} {o["P_MC"]:6.3f} {o["P_S_ph"]:7.3f} {o.get("P_PX5", float("nan")):7.3f}  {o["y"]}')


def main():
    a = sys.argv[1:]
    if a[:1] == ['--demo']: return demo(a[1] if len(a) > 1 else '2025_Lusail')
    before = headline(); t00 = time.time()
    for i, (what, d, f) in enumerate(STEPS, 1):
        if '--quick' in a and f in SLOW: print(f'[{i}/{len(STEPS)}] skip {f} (--quick)'); continue
        print(f'[{i}/{len(STEPS)}] {what}: {d}/{f}', flush=True); t0 = time.time()
        r = subprocess.run([sys.executable, f], cwd=R / d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf8', errors='replace')
        (R / d / f'{Path(f).stem}.run.log').write_text(r.stdout, encoding='utf8')
        if r.returncode: print(r.stdout[-3000:]); sys.exit(f'step failed: {d}/{f}')
        print(f'      done in {time.time() - t0:.0f}s')
    after = headline()
    print(f'\nAll steps done in {(time.time() - t00) / 60:.1f} min. Headline numbers (committed -> rerun):')
    for k in after: print(f'  {k:52s} {before.get(k)!s:>10} -> {after[k]}')


if __name__ == '__main__': main()
