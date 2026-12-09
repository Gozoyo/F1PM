import pickle, numpy as np, method as F
P = pickle.load(open('preds.pkl', 'rb'))
for c in ('MON', 'ITA', 'LASV', 'MEX', 'SIN'):
    z = F.Q.load(c); w = z['w']; print(c, z['win'])
    for k in range(0, len(z['G']), 10):
        f = lambda p: z['AC'][p[k].argmax()] + ' %.2f' % p[k].max()
        print('  lap', z['lap'][k], z['stat'][k], 'p_win circ %.2f pass %.2f mkt %.2f' % (P['F_circ'][c][k, w], P['F_circ_pass'][c][k, w], z['pa'][k, w]), '| top circ', f(P['F_circ'][c]), 'pass', f(P['F_circ_pass'][c]), 'mkt', f(z['pa']))
