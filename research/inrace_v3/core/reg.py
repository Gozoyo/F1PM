"""Race registry. Extends local_model/inrace_mc.py (imported, never modified)."""
import sys, os, json; sys.dont_write_bytecode = True
from pathlib import Path
V3 = Path(__file__).resolve().parents[1]; REV = V3.parent; RAW = V3 / 'raw'
sys.path.insert(0, str(REV / 'local_model'))
OLD = ('BEL', 'HUN', 'DUT', 'ITA'); MID = ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS')
MEET = dict(AUS=1279, CHI=1280, JAP=1281, MIA=1284, CAN=1285, MON=1286, BAR=1287, AUT=1288, BRI=1289, BEL=1290, HUN=1291, DUT=1292,
            ITA=1293, SPA=1294, AZE=1295, BAH=1308, SIN=1296, UNIS=1297, MEX=1298, BRAZ=1299)
KEV = {c: f'KXF1RACE-{c}' + ('26' if c in ('BAH', 'SIN', 'UNIS', 'MEX', 'BRAZ', 'LASV', 'QATA') else 'GP26') for c in list(MEET) + ['LASV', 'QATA']}
ORDER = list(MEET)[:-2] + ['MEX', 'BRAZ', 'LASV', 'QATA']
NEW = [c for c in ORDER if c not in OLD + MID]
NLAPS = dict(AUS=58, CHI=56, JAP=53, MIA=57, CAN=70, MON=78, BAR=66, AUT=71, BRI=52, MEX=71, BRAZ=71, LASV=50, QATA=57)  # scheduled distance
