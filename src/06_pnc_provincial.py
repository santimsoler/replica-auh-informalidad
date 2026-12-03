# -*- coding: utf-8 -*-
"""PNC por invalidez y empleo registrado privado por provincia (ANSES), 2001-2025 sin 2020.

y = log(aportantes privados en relacion de dependencia, BESS jurisdicciones cuadro 1.4)
x en tres versiones:
  V0  PNC cada 100 asalariados privados de 2003 (denominador fijo)
  V1  PNC cada 100 habitantes, poblacion fija de 2010 (2001-2025)
  V2  PNC cada 100 habitantes, poblacion de cada anio (2010-2025)
EF provincia + anio; rezago, lead (causalidad inversa), tendencias provinciales, sin Formosa,
subperiodos y 2SLS con instrumento shift-share (participacion 2003 x crecimiento nacional sin la
provincia).
"""
import numpy as np
import pandas as pd
from scipy import stats
from comun import aportantes_privados, pnc_invalidez, poblacion, mco_fe, demean, _cr1, PROVS, guardar

POB = poblacion()
B = aportantes_privados().merge(pnc_invalidez(), on=["prov", "anio"]).merge(POB, on=["prov", "anio"], how="left")
B = B.sort_values(["prov", "anio"])
b03 = B[B.anio == 2003].set_index("prov")
pob10 = POB[POB.anio == 2010].set_index("prov").poblacion
B["ly"] = np.log(B.aportantes)
B["pob10"] = B.prov.map(pob10)
B["V0"] = 100 * B.pnc_inv / B.prov.map(b03.aportantes)
B["V1"] = 100 * B.pnc_inv / B.prov.map(pob10)
B["V2"] = 100 * B.pnc_inv / B.poblacion
nac = B.groupby("anio").pnc_inv.sum()
crec = (B.anio.map(nac) - B.pnc_inv) / (nac.loc[2003] - B.prov.map(b03.pnc_inv))
B["Z_V0"] = B.prov.map(100 * b03.pnc_inv / b03.aportantes) * crec
B["Z_V1"] = B.prov.map(100 * b03.pnc_inv / pob10) * crec
for v in ("V0", "V1", "V2"):
    B["L1_" + v] = B.groupby("prov")[v].shift(1)
    B["F1_" + v] = B.groupby("prov")[v].shift(-1)
B = B[B.anio != 2020].copy()
TR = []
for pr in PROVS[1:]:
    B["tr_" + pr] = (B.prov == pr) * (B.anio - 2001)
    TR.append("tr_" + pr)
FE = ["prov", "anio"]


def iv(d, x, z):
    M = demean(np.column_stack([d.ly.values, d[x].values, d[z].values]), [d[f].values for f in FE])
    yt, xt, zt = M[:, 0], M[:, 1], M[:, 2]
    g = pd.factorize(d.prov)[0]
    G = len(np.unique(g))
    pi = (zt @ xt) / (zt @ zt)
    F_ = (pi / np.sqrt(_cr1(zt[:, None], xt - zt * pi, g, np.array([[1 / (zt @ zt)]]))[0, 0])) ** 2
    b = (zt @ yt) / (zt @ xt)
    u = yt - xt * b
    S = sum((zt[g == k] @ u[g == k]) ** 2 for k in np.unique(g))
    se = np.sqrt(G / (G - 1) * S / (zt @ xt) ** 2)
    return b, se, 2 * stats.t.sf(abs(b / se), G - 1), np.nan, F_, len(d)


def ols(d, xs, var, peso=None):
    tab, n, _ = mco_fe(d, "ly", xs, FE, [var], peso=peso)
    r = tab.iloc[0]
    return r.coef, r.ee_cluster_prov, r.p_cluster, r.p_wild, np.nan, n


filas = []
for ver, a0 in (("V0", 2001), ("V1", 2001), ("V2", 2010)):
    D = B[B.anio >= a0].dropna(subset=[ver])
    L = "L1_" + ver
    Dl = D.dropna(subset=[L])
    corr = [("contemporaneo", lambda: ols(D, [ver], ver)),
            ("contemporaneo, ponderado por poblacion 2010", lambda: ols(D, [ver], ver, "pob10")),
            ("rezago t-1, ponderado por poblacion 2010", lambda: ols(Dl, [L], L, "pob10")),
            ("rezago t-1", lambda: ols(Dl, [L], L)),
            ("rezago t-1 + tendencias provinciales", lambda: ols(Dl, [L] + TR, L)),
            ("rezago t-1 sin Formosa", lambda: ols(Dl[Dl.prov != "formosa"], [L], L)),
            ("rezago y lead: coef. del LEAD (causalidad inversa)",
             lambda: ols(Dl.dropna(subset=["F1_" + ver]), [L, "F1_" + ver], "F1_" + ver))]
    if ver != "V2":
        corr += [("2SLS shift-share", lambda: iv(D, ver, "Z_" + ver)),
                 ("rezago t-1, 2004-2015 (expansion)", lambda: ols(Dl[Dl.anio.between(2004, 2015)], [L], L)),
                 ("rezago t-1, 2016-2025", lambda: ols(Dl[Dl.anio.between(2016, 2025)], [L], L))]
    for nombre, f in corr:
        filas.append([ver, nombre, *f()])
T = pd.DataFrame(filas, columns=["version", "especificacion", "coef", "ee_cluster_prov", "p_cluster", "p_wild",
                                 "F_primera_etapa", "N"])
T["efecto_1DE_pct"] = 100 * T.coef * T.version.map({v: B[v].std() for v in ("V0", "V1", "V2")})
print("log aportantes privados sobre PNC invalidez\n", T.round(4).to_string(index=False))
ratios = B[B.anio.isin([2003, 2009, 2015, 2025])].pivot_table(index="prov", columns="anio", values="V1").reset_index()
guardar({"pnc_formalidad": T, "pnc_cada_100_hab": ratios,
         "panel": B[["prov", "anio", "aportantes", "pnc_inv", "poblacion", "V0", "V1", "V2"]]}, "06_pnc_provincial")
print("\nListo: results/06_pnc_provincial.xlsx")
