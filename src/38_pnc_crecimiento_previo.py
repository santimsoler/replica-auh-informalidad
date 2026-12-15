# -*- coding: utf-8 -*-
"""Causalidad inversa: las PNC crecieron despues de caidas de la actividad provincial?

Panel provincia-anio 2004-2024: altas netas de PNC por invalidez cada 100 hab. (BESS, poblacion fija de 2010)
contra el crecimiento del VAB provincial (CEPAL, precios de 2004) de los anios previos.
  1. dPNC_{p,t} = a_p + d_t + b1 * crec_{p,t-1} + b2 * crec_{p,t-2} (+ b0 * crec_{p,t}) + e      (errores por provincia)
  2. Corte transversal de la gran expansion: aumento de PNC 2007-2014 contra el crecimiento acumulado 2004-2007
     y contra el de 2007-2009 (la recesion de 2009).
Si las PNC respondieran a caidas de la actividad, b1 y b2 serian negativos.
"""
import numpy as np
import pandas as pd
import comun
from comun import pnc_invalidez, poblacion, vab_cepal, mco, guardar

P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
W = P.pivot(index="prov", columns="anio", values="pnc100")
V = vab_cepal().groupby(["prov", "anio"]).vab.sum().unstack()
G = 100 * np.log(V).diff(axis=1)
rows = []
for p in W.index:
    for t in range(2006, 2025):
        if t in W.columns and t - 1 in W.columns and p in G.index and t - 2 in G.columns:
            rows.append(dict(prov=p, anio=t, dpnc=W.loc[p, t] - W.loc[p, t - 1], c0=G.loc[p, t] if t in G.columns else np.nan,
                             c1=G.loc[p, t - 1], c2=G.loc[p, t - 2]))
D = pd.DataFrame(rows).dropna(subset=["c1", "c2"])
D = D[D.anio != 2020]
for a in sorted(D.anio.unique())[1:]:
    D["a_%d" % a] = (D.anio == a).astype(int)
for p in sorted(D.prov.unique())[1:]:
    D["p_" + p.replace(" ", "_")] = (D.prov == p).astype(int)
FE = [c for c in D.columns if c.startswith(("a_", "p_"))]
OUT = []
for nom, xs, w in (("rezagos 1 y 2", ["c1", "c2"], D), ("contemporaneo y rezagos", ["c0", "c1", "c2"], D.dropna(subset=["c0"])),
                   ("solo expansion 2006-2015", ["c1", "c2"], D[D.anio <= 2015]), ("reexpansion 2021-2024", ["c1", "c2"], D[D.anio >= 2021])):
    r, _, _ = mco(w, xs + [f for f in FE if w[f].any()], [], y="dpnc", grupo="prov")
    for x in xs:
        OUT.append([nom, x, r[x][0], r[x][1], r[x][2], len(w)])
R = pd.DataFrame(OUT, columns=["especificacion", "crecimiento", "coef_PNC_c100h_por_pp", "ee", "p", "N"])
pd.set_option("display.width", 200)
print("1. Altas netas de PNC y crecimiento previo del VAB provincial (efectos de provincia y anio)\n", R.round(4).to_string(index=False))
X = pd.DataFrame({"exp_07_14": W[2014] - W[2007], "crec_04_07": np.log(V[2007] / V[2004]) * 100,
                  "crec_07_09": np.log(V[2009] / V[2007]) * 100, "pnc_2007": W[2007]}).dropna()
print("\n2. Corte transversal (24 provincias): correlaciones\n", X.corr().round(2).to_string())
for x in ("crec_04_07", "crec_07_09"):
    r, _, _ = mco(X.assign(g=1, i=np.arange(len(X))), [x, "pnc_2007"], [], y="exp_07_14", grupo="i")
    print("   aumento PNC 2007-14 ~ %s (+ nivel 2007): b = %.3f (ee %.3f, p %.3f)" % (x, r[x][0], r[x][1], r[x][2]))
guardar({"panel": R, "corte": X.reset_index()}, "38_pnc_crecimiento_previo")
