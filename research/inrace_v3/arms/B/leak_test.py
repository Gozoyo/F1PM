"""features(X,T) must equal features(truncate(X,T),T): 5 races of 2026 and 4 of 2023-25, every 6th minute"""
import features as F, numpy as np
for c in ['AUS', 'MON', 'ITA', 'MEX', 'DUT', '2023_Mexico City_9181', '2024_Lusail_9655', '2025_Zandvoort_9920', '2023_Baku_9070']:
    X = F.hist_X(c) if c[:2] == '20' else F.Q.loadX(c); n = 0; bad = 0
    for T in F.M.minutes(X)[::6]:
        a = F.features(X, T); Y = F.M.truncate(X, T); b = F.features(Y, T); n += 1
        if not np.allclose(a, b, equal_nan=True): bad += 1; print('LOOK-AHEAD', c, T, sorted({F.RAW[j] for j in np.argwhere(~np.isclose(a, b))[:, 1]}))
    print(c, 'minutes', n, 'bad', bad, flush=True)
