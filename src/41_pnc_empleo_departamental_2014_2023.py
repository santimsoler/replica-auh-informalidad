# -*- coding: utf-8 -*-
"""Dinamica 2014-2023: empleo asalariado registrado por departamento (CEP XXI, SIPA) segun la exposicion a PNC.

Datos: puestos de trabajo asalariados registrados por departamento, mensual 2014-2023 (CEP XXI): privado,
publico y total (data/cep). Promedio anual; celdas con secreto estadistico (-99) como faltantes.
Exposicion (censos, script 37b): cambio de la proporcion de 18-59 con solo PNC 2010-2022, estandarizado.
Poblacion: personas de 18 a 64 del censo 2010 (denominador fijo).

  log(puestos)_dt = efectos de departamento + efectos de provincia x anio + sum_t b_t * Exposicion_d * 1[anio = t]
Referencia 2019 (antes de la reexpansion 2020-2023 del gobierno de Fernandez). Ponderado por la poblacion,
errores por provincia. b_t < 0 desde 2020: los departamentos mas expuestos pierden empleo registrado relativo.
Prueba de tendencias previas 2014-2018.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import DATA, mco, guardar, FIG

PROV_COD = {2: "caba", 6: "buenos aires", 10: "catamarca", 14: "cordoba", 18: "corrientes", 22: "chaco", 26: "chubut",
            30: "entre rios", 34: "formosa", 38: "jujuy", 42: "la pampa", 46: "la rioja", 50: "mendoza", 54: "misiones",
            58: "neuquen", 62: "rio negro", 66: "salta", 70: "san juan", 74: "san luis", 78: "santa cruz",
            82: "santa fe", 86: "santiago del estero", 90: "tucuman", 94: "tierra del fuego"}
REF = 2019


def censo(anio):
    d = pd.read_csv(os.path.join(DATA, "censo", "censo%d_dpto_aglo.csv" % anio))
    d = d[d.dpto > 0].copy()
    d["dpto"] = np.where(d.dpto // 1000 == 2, 2000, d.dpto)
    return d.groupby("dpto").sum(numeric_only=True)


c10, c22 = censo(2010), censo(2022)
X = pd.DataFrame({"pnc10": 100 * c10.pnc18_59 / c10.pob18_59, "pnc22": 100 * c22.pnc18_59 / c22.pob18_59,
                  "pob": c10.pob18_64}).dropna()
X["dpnc"] = X.pnc22 - X.pnc10
X = X[X.pob > 500]
X["E"] = (X.dpnc - X.dpnc.mean()) / X.dpnc.std()
X["E_stock"] = (X.pnc22 - X.pnc22.mean()) / X.pnc22.std()

OUT, ESS = [], {}
for sector in ("priv", "pub", "total"):
    C = pd.read_csv(os.path.join(DATA, "cep", "puestos_depto_%s.csv" % sector))
    C = C[C.codigo_departamento_indec.notna()]
    C["dpto"] = C.codigo_departamento_indec.astype(int)
    C["dpto"] = np.where(C.dpto // 1000 == 2, 2000, C.dpto)
    C["anio"] = C.fecha.str[:4].astype(int)
    C["puestos"] = C.puestos.where(C.puestos >= 0)
    A = C.groupby(["dpto", "anio"]).puestos.mean().reset_index()
    A = A[A.puestos > 0].merge(X, left_on="dpto", right_index=True)
    A["ly"] = np.log(A.puestos)
    A["prov"] = (A.dpto // 1000).map(PROV_COD)
    anios = sorted(A.anio.unique())
    for e_nom in ("E", "E_stock"):
        w = A.copy()
        xs = []
        for a in anios:
            if a != REF:
                w["b_%d" % a] = w[e_nom] * (w.anio == a)
                xs.append("b_%d" % a)
        # efectos de departamento por desvio de la media (within) y de provincia x anio con dummies
        w["ly_w"] = w.ly - w.groupby("dpto").ly.transform("mean")
        for c in xs:
            w[c] = w[c] - w.groupby("dpto")[c].transform("mean")
        fe = []
        for (p, a), _ in w.groupby(["prov", "anio"]):
            c = "pa_%s_%d" % (p[:8].replace(" ", "_"), a)
            w[c] = ((w.prov == p) & (w.anio == a)).astype(float)
            w[c] = w[c] - w.groupby("dpto")[c].transform("mean")
            fe.append(c)
        r, V, nom = mco(w, xs + fe[1:], [], y="ly_w", grupo="prov", peso="pob")
        pre = [c for c in xs if int(c[2:]) < REF]
        idx = [nom.index(c) for c in pre]
        th = np.array([r[c][0] for c in pre])
        F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pre)
        es = pd.DataFrame({"anio": [int(c[2:]) for c in xs], "coef_%": [100 * r[c][0] for c in xs],
                           "ee": [100 * r[c][1] for c in xs], "p": [r[c][2] for c in xs]})
        ESS[(sector, e_nom)] = es
        post = es[es.anio >= 2020]
        OUT.append([sector, e_nom, stats.f.sf(F, len(pre), 23), post["coef_%"].mean(), A.dpto.nunique()])
        print("\nSector %s, exposicion %s: tendencias previas 2014-2018 p = %.3f\n" % (sector, e_nom, stats.f.sf(F, len(pre), 23)),
              es.round(3).to_string(index=False))
R = pd.DataFrame(OUT, columns=["sector", "exposicion", "p_tendencias_previas", "efecto_medio_2020_2023_%", "departamentos"])
print("\nResumen (efecto en % de puestos registrados por 1 desvio de exposicion, contra 2019)\n", R.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, s in zip(axs, ("priv", "pub", "total")):
    e = pd.concat([ESS[(s, "E")], pd.DataFrame({"anio": [REF], "coef_%": [0.0], "ee": [0.0], "p": [np.nan]})]).sort_values("anio")
    ax.errorbar(e.anio, e["coef_%"], yerr=1.96 * e.ee, fmt="o-", color="#5b8fc7", ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axvspan(2019.5, 2023.5, color="#c0632b", alpha=0.08, lw=0)
    ax.set_title({"priv": "privado", "pub": "publico", "total": "total"}[s], fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("% de puestos registrados por 1 desvio\nde expansion de PNC 2010-22 (ref. 2019)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig29_pnc_empleo_departamental%s.png" % comun.SUFIJO))
guardar({"resumen": R, **{"es_%s_%s" % k: v for k, v in ESS.items()}}, "41_pnc_empleo_departamental_2014_2023")
print("\nListo")
