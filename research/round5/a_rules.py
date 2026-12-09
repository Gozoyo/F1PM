"""Part A policies 1-3 (NoTrade, Rule R1-R6, MC-edge) with nested theta, and Part B2 in-race role ablations. Writes a_rules.json."""
from a_common import *


def ll_diff(R):
    w = R['w']; return float((-np.log(np.clip(R['c1'][:, w], 1e-4, 1)) + np.log(np.clip(R['pa'][:, w], 1e-4, 1))).mean())


def veto_map(codes):
    """researcher veto (B2): previous <=5 races in date order, >=3 needed else allowed; veto if mean LL(C1)-LL(mkt_add) > 0"""
    d = {c: ll_diff(race_data(c)) for c in codes}; out = {}
    for i, c in enumerate(codes):
        prev = codes[max(0, i - 5):i]; out[c] = bool(len(prev) >= 3 and np.mean([d[x] for x in prev]) > 0)
    return out, d


def theta_family(fn, codes, ths=THETA):
    """fn(R, th) -> (pnl, log); nested theta per race; returns per-race dict"""
    tab = {c: {t: fn(race_data(c), t) for t in ths} for c in codes}; pn = {c: {t: v[0] for t, v in tab[c].items()} for c in codes}
    ch = nested_theta(pn); out = {}
    for c in codes:
        p, lg = tab[c][ch[c]]; out[c] = dict(theta=ch[c], pnl=p, trades=n_trades(lg), opens=sum(z['act'] == 'open' for z in lg), log=lg)
    return out, pn


def summary(per):
    x = [per[c]['pnl'] for c in per]; b = rboot(x); xs = sorted(x)
    return dict(pnl=b, trades=int(sum(per[c]['trades'] for c in per)), without_best=float(np.mean(xs[:-1])), per_race={c: round(per[c]['pnl'], 3) for c in per})


def paired(a, b, codes):
    return rboot([a[c]['pnl'] - b[c]['pnl'] for c in codes])


if __name__ == '__main__':
    codes = RACES; out = {}
    rule, rule_tab = theta_family(lambda R, t: run_rule(R, t), codes)
    mce, mce_tab = theta_family(lambda R, t: run_mcedge(R, t), codes)
    out['A'] = dict(NoTrade=dict(pnl=rboot([0.] * len(codes)), trades=0), Rule=summary(rule), MCedge=summary(mce), theta_rule=all_theta(rule_tab), theta_mce=all_theta(mce_tab),
                    rule_theta_table={str(t): float(np.mean([rule_tab[c][t] for c in codes])) for t in THETA}, mce_theta_table={str(t): float(np.mean([mce_tab[c][t] for c in codes])) for t in THETA},
                    Rule_vs_MCedge=paired(rule, mce, codes))
    # ---- B2: in-race ablations of the 6+1 roles, using the rule as the full pipeline
    veto, lld = veto_map(codes)
    full, _ = theta_family(lambda R, t: run_rule(R, t, veto=veto[R['code']]), codes)
    no_res, _ = theta_family(lambda R, t: run_rule(R, t), codes)
    no_str, _ = theta_family(lambda R, t: run_rule(R, t, freeze=False, rain_stop=False, veto=veto[R['code']]), codes)
    no_ana = {c: dict(zip(('pnl', 'log'), run_rule(race_data(c), 0., spread_cap=None, cap=None, veto=veto[c]))) for c in codes}
    for c in codes: no_ana[c].update(theta=0., trades=n_trades(no_ana[c]['log']))
    no_boss = {c: dict(zip(('pnl', 'log'), run_mcedge(race_data(c), 0., cap=None))) for c in codes}
    for c in codes: no_boss[c].update(theta=0., trades=n_trades(no_boss[c]['log']))
    V = dict(full=full, no_researcher=no_res, no_strategist=no_str, no_analyst=no_ana, no_boss=no_boss)
    out['B2'] = dict(veto=veto, ll_c1_minus_mktadd=lld, variants={k: summary(v) for k, v in V.items()}, full_minus={k: paired(full, v, codes) for k, v in V.items() if k != 'full'},
                     identical_decisions={k: all([(z['k'], z['j'], z['act'], z['side']) for z in full[c]['log']] == [(z['k'], z['j'], z['act'], z['side']) for z in v[c]['log']] for c in codes) for k, v in V.items()})
    # trades in neutral/yellow minutes for no_strategist
    out['B2']['no_strategist_trades_in_events'] = sum(1 for c in codes for z in no_str[c]['log'] if z['act'] == 'open' and (race_data(c)['stat'][z['k']] != 'GREEN' or race_data(c)['yellow'][z['k']]))
    logs = {k: {c: v[c]['log'] for c in codes} for k, v in dict(Rule=rule, MCedge=mce, **{'B2_' + a: b for a, b in V.items()}).items()}
    (R5 / 'a_rules_logs.pkl').write_bytes(pickle.dumps(dict(logs=logs, per={k: {c: v[c]['pnl'] for c in codes} for k, v in dict(Rule=rule, MCedge=mce, **{'B2_' + a: b for a, b in V.items()}).items()},
                                                            theta={k: {c: v[c]['theta'] for c in codes} for k, v in dict(Rule=rule, MCedge=mce).items()})))
    (R5 / 'a_rules.json').write_text(json.dumps(out, indent=1, default=float))
    for k in ('Rule', 'MCedge'): print(k, out['A'][k]['pnl'], out['A'][k]['trades'])
    print('theta tables', out['A']['rule_theta_table'], out['A']['mce_theta_table'])
    print('veto', veto)
    for k, v in out['B2']['variants'].items(): print('B2', k, v['pnl'], v['trades'])
    for k, v in out['B2']['full_minus'].items(): print('full-', k, v)
    print('identical', out['B2']['identical_decisions'], 'events trades', out['B2']['no_strategist_trades_in_events'])
