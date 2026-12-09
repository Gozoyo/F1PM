"""Merge part outputs into results.json."""
from r7 import *
out = dict(note='Round 7. All models trained from scratch locally on our cached OpenF1/Kalshi data; no pretrained model. CIs: 95% race bootstrap, B=10000, seed 598.')
for k, f in (('A', 'partA.json'), ('B', 'partB.json'), ('C', 'partC.json'), ('D_prerace', 'partD_pre.json'), ('D_inrace', 'partD_in.json'), ('posthoc', 'extra.json')):
    out[k] = json.loads((HERE / f).read_text())
jdump(out, HERE / 'results.json'); print('ok', list(out))
