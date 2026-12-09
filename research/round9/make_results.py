"""results.json = prerace9 + inrace9 + data report (bets lists dropped)."""
from r9 import *
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k not in ('bets', 'per', 'per_race', 'per_race_ll')}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
R = dict(prerace=strip(json.loads((HERE / 'prerace9.json').read_text(encoding='utf8'))), inrace=strip(json.loads((HERE / 'inrace9.json').read_text(encoding='utf8'))),
         data=json.loads((HERE / 'data_report.json').read_text(encoding='utf8')))
(HERE / 'results.json').write_text(json.dumps(R, indent=1), encoding='utf8'); print('ok', len(json.dumps(R)))
