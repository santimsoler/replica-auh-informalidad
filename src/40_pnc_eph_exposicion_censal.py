# -*- coding: utf-8 -*-
"""Transiciones de la EPH con la exposicion a PNC del censo medida en cada aglomerado.

Cada aglomerado de la EPH se asigna a los departamentos que lo forman (lista abajo; el GBA son los partidos cuya
poblacion esta mayoritariamente en el aglomerado 1 del censo 2022). Exposicion: proporcion de personas de 18 a 59
que cobran solo PNC en la parte URBANA de esos departamentos, en 2022 (acumulada desde 2003, cuando casi no
habia PNC) y su cambio 2010-2022. Se reestima el disenio de los scripts 34 y 36 (muestra de G&G sin condicion de
hijos, region x panel, aglomerado, control PBG, errores por aglomerado, RI dentro de la region).
FORMALIDAD=calib CALIB_ML=1.
"""
import os
import re
import difflib
import unicodedata
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, mco, guardar, REGION_PROV, DATA

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"
rng = np.random.default_rng(2026)
NPERM = 199
nz = lambda s: re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())

# aglomerado EPH -> (provincia INDEC, departamentos)
AGLOS = {2: (6, ["La Plata", "Berisso", "Ensenada"]), 3: (6, ["Bahia Blanca"]), 4: (82, ["Rosario", "San Lorenzo"]),
         5: (82, ["La Capital"]), 6: (30, ["Parana"]), 7: (54, ["Capital"]), 8: (22, ["San Fernando"]),
         9: (26, ["Escalante"]), 10: (50, ["Capital", "Godoy Cruz", "Guaymallen", "Las Heras", "Lujan de Cuyo", "Maipu"]),
         12: (18, ["Capital"]), 13: (14, ["Capital"]), 14: (30, ["Concordia"]), 15: (34, ["Formosa"]),
         17: (58, ["Confluencia"]), 18: (86, ["Capital", "Banda"]), 19: (38, ["Dr. Manuel Belgrano", "Palpala"]),
         20: (78, ["Guer Aike"]), 22: (10, ["Capital", "Valle Viejo", "Fray Mamerto Esquiu"]), 23: (66, ["Capital"]),
         25: (46, ["Capital"]), 26: (74, ["Juan Martin de Pueyrredon"]),
         27: (70, ["Capital", "Rawson", "Rivadavia", "Santa Lucia", "Chimbas"]),
         29: (90, ["Capital", "Yerba Buena", "Tafi Viejo", "Cruz Alta", "Lules"]), 30: (42, ["Capital", "Toay"]),
         31: (94, ["Ushuaia", "Rio Grande"]), 34: (6, ["General Pueyrredon"]), 36: (14, ["Rio Cuarto"]),
         38: (6, ["San Nicolas"]), 91: (26, ["Rawson"]), 93: (62, ["Adolfo Alsina"])}
DN = pd.read_csv(os.path.join(DATA, "censo_raw", "dpto2022.csv"), encoding="utf-8", encoding_errors="replace")
DN["n"] = DN.nomdpto.map(nz)


def buscar(pk, nombre):
    c = DN[DN.dpto // 1000 == pk]
    sc = c.n.map(lambda x: difflib.SequenceMatcher(None, x, nz(nombre)).ratio())
    assert sc.max() >= 0.75, (pk, nombre, c.nomdpto.tolist())
    return int(c.dpto.iloc[int(sc.argmax())])


MAP = {ag: [buscar(pk, n) for n in ns] for ag, (pk, ns) in AGLOS.items()}
C22 = pd.read_csv(os.path.join(DATA, "censo", "censo2022_dpto_aglo.csv"))
sh = C22.assign(g=C22.aglo == 1).groupby("dpto").apply(lambda z: z.pob[z.g].sum() / z.pob.sum())
MAP[33] = [d for d in sh[sh > 0.5].index if d // 1000 == 6]
MAP[32] = "caba"


def expo(anio):
    d = pd.read_csv(os.path.join(DATA, "censo", "censo%d_dpto_aglo.csv" % anio))
    d = d[d.urp == 1]
    out = {}
    for ag, ds in MAP.items():
        g = d[d.dpto // 1000 == 2] if ds == "caba" else d[d.dpto.isin(ds)]
        out[ag] = 100 * g.pnc18_59.sum() / g.pob18_59.sum()
    return pd.Series(out)


E10, E22 = expo(2010), expo(2022)
EXP = pd.DataFrame({"pnc_2010": E10, "pnc_2022": E22, "cambio": E22 - E10})
print("Exposicion censal por aglomerado (parte urbana de sus departamentos, % de 18-59 con solo PNC)\n",
      EXP.round(2).sort_values("pnc_2022").to_string())
std = lambda s: (s - s.mean()) / s.std()
INTS = {"stock 2022": std(EXP.pnc_2022), "cambio 2010-2022": std(EXP.cambio)}

D = paneles_gg(desde=2004, hasta=2024)
D = D[D.crec_pbg.notna() & D.AGLOMERADO.isin(EXP.index)].copy()
D["region_p"] = D.prov.map(REGION_PROV)
D["etapa"] = np.select([D.anio <= 2006, D.anio == 2007, D.anio <= 2014, D.anio <= 2019],
                       ["pre", "transicion", "expansion", "meseta"], "reexpansion")
ETAPAS = ["transicion", "expansion", "meseta", "reexpansion"]
CTRL = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]
anios, regiones, ags = sorted(D.anio.unique()), sorted(D.region_p.unique()), sorted(D.AGLOMERADO.unique())
FE = []
for r in regiones:
    for a in anios:
        if (r, a) != (regiones[0], anios[0]):
            c = "ra_%s_%d" % (r[:6], a)
            D[c] = ((D.region_p == r) & (D.anio == a)).astype(int)
            FE.append(c)
for ag in ags[1:]:
    D["ag_%d" % ag] = (D.AGLOMERADO == ag).astype(int)
    FE.append("ag_%d" % ag)
reg_ag = D.groupby("AGLOMERADO").region_p.first()


def estimar(w, intens):
    X = pd.DataFrame({"I_" + e: intens * (w.etapa == e) for e in ETAPAS}, index=w.index)
    z = pd.concat([w, X], axis=1)
    r, _, _ = mco(z, list(X.columns) + CTRL + [f for f in FE if z[f].any()], [], y="y", grupo="AGLOMERADO", peso="PONDERA")
    return r


def permutar(I):
    s = I.copy()
    for r in regiones:
        a = [x for x in I.index if reg_ag.get(x) == r]
        s.loc[a] = rng.permutation(I.loc[a].to_numpy())
    return s


FIL = []
for nom_i, I in INTS.items():
    I = I.dropna()           # Tierra del Fuego cambio sus codigos de departamento entre 2010 y 2022
    Dv = D[D.AGLOMERADO.isin(I.index)]
    for nom, w in (("todos", Dv), ("sin hijos (no cobran AUH)", Dv[Dv.treat == 0])):
        r = estimar(w, w.AGLOMERADO.map(I))
        sims = np.array([[rr["I_" + e][0] for e in ETAPAS] for rr in
                         (estimar(w, w.AGLOMERADO.map(permutar(I))) for _ in range(NPERM))])
        for i, e in enumerate(ETAPAS):
            b = r["I_" + e][0]
            FIL.append([nom_i, nom, e, 100 * b, 100 * r["I_" + e][1], r["I_" + e][2],
                        np.mean(np.abs(sims[:, i]) >= abs(b) - 1e-12), len(w)])
        print("  listo:", nom_i, nom)
R = pd.DataFrame(FIL, columns=["exposicion", "muestra", "etapa", "pp_por_1_desvio", "ee", "p_cluster", "p_RI", "N"])
pd.set_option("display.width", 220)
print("\nEfecto de 1 desvio de exposicion censal a PNC sobre la transicion a formal (pp), contra 2004-2006\n",
      R.round(3).to_string(index=False))
print("Desvio de la exposicion entre aglomerados: stock 2022 %.2f pp; cambio %.2f pp"
      % (EXP.pnc_2022.std(), EXP.cambio.std()))
guardar({"exposicion_aglomerados": EXP.reset_index().rename(columns={"index": "aglomerado"}), "estimaciones": R},
        "40_pnc_eph_exposicion_censal")
print("\nListo")
