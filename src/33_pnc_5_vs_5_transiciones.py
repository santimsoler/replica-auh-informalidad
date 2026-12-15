# -*- coding: utf-8 -*-
"""PNC por invalidez: las 5 provincias que mas expandieron frente a las 5 que menos, con las transiciones de
Garganta y Gasparini.

Muestra y reglas: las del script 32 (G&G sin la condicion de hijos: 18-70, sin educacion superior,
desocupados o informales en t, hogares sin miembros formales, deciles 1-3; formalidad FORMALIDAD=calib con
CALIB_ML=1; resultado formal en t+1; control por crecimiento del producto provincial).
Tratadas: Santiago del Estero, Chaco, Formosa, Misiones, Corrientes (de 0,45 PNC cada 100 hab. en 2004 a 7,1
en 2014). Control: Tierra del Fuego, CABA, Santa Cruz, Santa Fe, Chubut (de 0,15 a 0,95).
La brecha crece poco hasta 2007 y explota desde 2008: pre = paneles 2004-2006, transicion = 2007,
expansion = 2008-2014, meseta = 2015-2019, reexpansion = 2021-2024.

  formal_{i,t+1} = efectos de panel + efectos de provincia + controles + crec. PBG
                   + sum_k b_k * T_p * 1[panel = k]           (event study, referencia 2006)
                   + d_e * T_p * 1[etapa = e]                 (diferencias en diferencias por etapa)
Separacion de la AUH (que tambien pego mas en las tratadas): (a) control con hijos x panel; (b) muestra de
personas sin hijos menores en el hogar, que no pueden cobrar AUH.
Inferencia: errores agrupados por provincia (10 grupos, poco confiables) e inferencia por aleatorizacion con
las 252 formas de elegir 5 tratadas entre las 10 provincias.
Grupos: cuentapropistas en t, 50-70 anios. Variante con tendencias lineales por provincia.
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, mco, guardar, FIG

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"
TRAT = ["santiago del estero", "chaco", "formosa", "misiones", "corrientes"]
CTRL = ["tierra del fuego", "caba", "santa cruz", "santa fe", "chubut"]
PROV10 = TRAT + CTRL
REF = 2006

D = paneles_gg(desde=2004, hasta=2024)
D = D[D.prov.isin(PROV10) & D.crec_pbg.notna()].copy()
D["etapa"] = np.select([D.anio <= 2006, D.anio == 2007, D.anio <= 2014, D.anio <= 2019],
                       ["pre", "transicion", "expansion", "meseta"], "reexpansion")
anios = sorted(D.anio.unique())
for a in anios[1:]:
    D["p_%d" % a] = (D.anio == a).astype(int)
    D["h_%d" % a] = D.treat * D["p_%d" % a]          # con hijos x panel (AUH)
for pr in PROV10[1:]:
    D["pv_" + pr.replace(" ", "_")] = (D.prov == pr).astype(int)
    D["tr_" + pr.replace(" ", "_")] = D["pv_" + pr.replace(" ", "_")] * (D.anio - 2004)
FE = ["p_%d" % a for a in anios[1:]] + ["pv_" + p.replace(" ", "_") for p in PROV10[1:]]
TEND = ["tr_" + p.replace(" ", "_") for p in PROV10[1:]]
CTRL_X = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]
ETAPAS = ["transicion", "expansion", "meseta", "reexpansion"]
D["cat"] = np.select([D.ESTADO == 2, D.CAT_OCUP == 3, D.CAT_OCUP == 2], ["desocupado", "asalariado", "cuentapropista"], "otro")
print("N:", len(D), "| tratadas:", D.prov.isin(TRAT).sum(), "| paneles:", anios)


def regresores(w, tratadas, modo, extra):
    T = w.prov.isin(tratadas).astype(int)
    X = pd.DataFrame(index=w.index)
    if modo == "etapas":
        for e in ETAPAS:
            X["T_" + e] = T * (w.etapa == e)
    else:
        for a in anios:
            if a != REF:
                X["T_%d" % a] = T * (w.anio == a)
    return X


def estimar(w, tratadas=TRAT, modo="etapas", extra=(), y="y"):
    X = regresores(w, tratadas, modo, extra)
    z = pd.concat([w, X], axis=1)
    xs = list(X.columns) + CTRL_X + [f for f in FE + list(extra) if z[f].any()]
    r, V, nom = mco(z, xs, [], y=y, grupo="prov", peso="PONDERA")
    return r, V, nom, list(X.columns)


def ri(w, est_obs, extra=(), y="y"):
    """p-valor por aleatorizacion de cada coeficiente de etapa: 252 asignaciones de 5 tratadas entre 10."""
    sims = []
    for tr in combinations(PROV10, 5):
        r, _, _, cols = estimar(w, list(tr), extra=extra, y=y)
        sims.append([r[c][0] for c in cols])
    sims = np.array(sims)
    return {e: np.mean(np.abs(sims[:, i]) >= abs(est_obs[e]) - 1e-12) for i, e in enumerate(["T_" + x for x in ETAPAS])}


pd.set_option("display.width", 230)
MUESTRAS = {
    "todos": (D, ()),
    "todos + con hijos x panel (AUH)": (D, tuple("h_%d" % a for a in anios[1:])),
    "sin hijos (no cobran AUH)": (D[D.treat == 0], ()),
    "todos + tendencias provinciales": (D, tuple(TEND)),
    "cuentapropistas en t": (D[D.cat == "cuentapropista"], ()),
    "cuentapropistas sin hijos": (D[(D.cat == "cuentapropista") & (D.treat == 0)], ()),
    "50-70 anios": (D[D.age >= 50], ()),
}
FIL = []
for nom, (w, extra) in MUESTRAS.items():
    r, V, n_, cols = estimar(w, extra=extra)
    obs = {c: r[c][0] for c in cols}
    pri = ri(w, obs, extra=extra)
    fila = [nom, len(w)]
    for e in ETAPAS:
        c = "T_" + e
        fila += [100 * r[c][0], r[c][2], pri[c]]
    FIL.append(fila)
    print("  listo:", nom)
cols = ["muestra", "N"] + [x for e in ETAPAS for x in (e + "_pp", e + "_p_cluster", e + "_p_RI")]
DD = pd.DataFrame(FIL, columns=cols)
print("\nDiferencias en diferencias por etapa contra los paneles 2004-2006 (pp de transicion a formal)\n",
      DD.round(3).to_string(index=False))

# ---------------------------------------------------------------- event study
ES = {}
for nom in ("todos", "sin hijos (no cobran AUH)"):
    w, extra = MUESTRAS[nom]
    r, V, nm, cols = estimar(w, modo="anios", extra=extra)
    pre = [c for c in cols if int(c[2:]) < REF]
    idx = [nm.index(c) for c in pre]
    th = np.array([r[c][0] for c in pre])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pre)
    ES[nom] = pd.DataFrame({"panel": [int(c[2:]) for c in cols], "coef_pp": [100 * r[c][0] for c in cols],
                            "ee": [100 * r[c][1] for c in cols], "p": [r[c][2] for c in cols]})
    print("\nEvent study (%s), referencia %d; tendencias previas (2004-2005): p = %.3f\n" % (nom, REF, stats.f.sf(F, len(pre), 9)),
          ES[nom].round(3).to_string(index=False))

# brecha de transicion por grupo y panel (descriptivo)
G = (D.assign(g=np.where(D.prov.isin(TRAT), "tratadas", "control")).groupby(["anio", "g"])
     .apply(lambda z: 100 * np.average(z.y, weights=z.PONDERA)).unstack("g"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, nom in zip(axs, ES):
    e = ES[nom]
    e = pd.concat([e, pd.DataFrame({"panel": [REF], "coef_pp": [0.0], "ee": [0.0], "p": [np.nan]})]).sort_values("panel")
    ax.errorbar(e.panel, e.coef_pp, yerr=1.96 * e.ee, fmt="o-", color="#5b8fc7", ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axvspan(2007.5, 2014.5, color="#c0632b", alpha=0.08, lw=0)
    ax.set_title(nom, fontsize=10, loc="left")
    ax.set_xticks(range(2004, 2025, 4))
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("tratadas - control (pp), ref. %d" % REF)
fig.suptitle("PNC: 5 provincias de mayor expansion vs 5 de menor; transicion de informal a formal (sombreado: expansion)",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig24_pnc_5vs5%s.png" % comun.SUFIJO))

guardar({"did_etapas": DD, "event_study_todos": ES["todos"], "event_study_sin_hijos": ES["sin hijos (no cobran AUH)"],
         "tasas": G.reset_index()}, "33_pnc_5_vs_5_transiciones")
print("\nListo")
