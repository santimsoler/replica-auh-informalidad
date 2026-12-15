# -*- coding: utf-8 -*-
"""PNC por invalidez y transiciones a la formalidad: las 24 provincias, comparando solo dentro de cada region.

Muestra y reglas: las de los scripts 32-33 (G&G sin condicion de hijos; FORMALIDAD=calib CALIB_ML=1; formal en
t+1; paneles 2004-2024 sin pandemia; control por crecimiento del producto provincial).
La comparacion 5 vs 5 enfrentaba al NEA y NOA con la Patagonia y CABA. Aca los efectos fijos de region x panel
absorben todo lo que le pasa a una region en un anio (ciclo regional, AUH regional): la identificacion sale de
provincias VECINAS con distinta expansion de PNC (p. ej. Corrientes y Misiones contra Entre Rios en el NEA
ampliado; Santiago del Estero contra Tucuman en el NOA).

Exposicion:
  (A) intensidad: aumento de PNC cada 100 hab. entre 2007 y 2014 (la expansion), estandarizado (desvio 1)
      x etapa (transicion 2007, expansion 2008-2014, meseta 2015-2019, reexpansion 2021-2024; base 2004-2006)
      y x panel (event study, referencia 2006).
  (B) flujo: altas netas de PNC cada 100 hab. entre t y t+1 (como el script 32), con su placebo (t+1 a t+2).
  formal_{i,t+1} = efectos de region x panel + efectos de provincia + controles + crec_pbg + exposicion
Inferencia: errores agrupados por provincia (24) e inferencia por aleatorizacion permutando la intensidad
entre provincias DENTRO de cada region (499 permutaciones).
Muestras: todos; sin hijos (no cobran AUH); cuentapropistas en t; 50-70 anios.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, pnc_invalidez, poblacion, mco, guardar, FIG, REGION_PROV

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"
REF = 2006
ETAPAS = ["transicion", "expansion", "meseta", "reexpansion"]
NPERM = 499
rng = np.random.default_rng(2026)

P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
W = P.pivot(index="prov", columns="anio", values="pnc100")
INT = (W[2014] - W[2007])
INT_S = (INT - INT.mean()) / INT.std()

D = paneles_gg(desde=2004, hasta=2024)
D = D[D.crec_pbg.notna()].copy()
D["region_p"] = D.prov.map(REGION_PROV)
D["intens"] = D.prov.map(INT_S)
D["dpnc"] = [W.loc[p, a + 1] - W.loc[p, a] for p, a in zip(D.prov, D.anio)]
D["dpnc_lead"] = [W.loc[p, a + 2] - W.loc[p, a + 1] if a + 2 in W.columns else np.nan for p, a in zip(D.prov, D.anio)]
D["etapa"] = np.select([D.anio <= 2006, D.anio == 2007, D.anio <= 2014, D.anio <= 2019],
                       ["pre", "transicion", "expansion", "meseta"], "reexpansion")
anios = sorted(D.anio.unique())
regiones = sorted(D.region_p.unique())
provs = sorted(D.prov.unique())
FE = []
for r in regiones:
    for a in anios:
        if (r, a) != (regiones[0], anios[0]):
            c = "ra_%s_%d" % (r[:6].replace(" ", "_"), a)
            D[c] = ((D.region_p == r) & (D.anio == a)).astype(int)
            FE.append(c)
for pr in provs[1:]:
    c = "pv_" + pr.replace(" ", "_")
    D[c] = (D.prov == pr).astype(int)
    FE.append(c)
CTRL = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]
D["cat"] = np.select([D.ESTADO == 2, D.CAT_OCUP == 3, D.CAT_OCUP == 2], ["desocupado", "asalariado", "cuentapropista"], "otro")
print("N:", len(D), "| provincias:", len(provs), "| regiones:", regiones)
print("\nAumento de PNC cada 100 hab. 2007-2014 por provincia, agrupado por region\n",
      pd.DataFrame({"region": INT.index.map(REGION_PROV), "aumento": INT.round(2)}).sort_values(["region", "aumento"]).to_string())


def X_int(w, intens, modo):
    X = pd.DataFrame(index=w.index)
    if modo == "etapas":
        for e in ETAPAS:
            X["I_" + e] = intens * (w.etapa == e)
    else:
        for a in anios:
            if a != REF:
                X["I_%d" % a] = intens * (w.anio == a)
    return X


def estimar(w, intens=None, modo="etapas", y="y"):
    intens = w.intens if intens is None else intens
    X = X_int(w, intens, modo)
    z = pd.concat([w, X], axis=1)
    xs = list(X.columns) + CTRL + [f for f in FE if z[f].any()]
    r, V, nom = mco(z, xs, [], y=y, grupo="prov", peso="PONDERA")
    return r, V, nom, list(X.columns)


def permutar_en_region():
    s = INT_S.copy()
    for r in regiones:
        ps = [p for p in INT_S.index if REGION_PROV.get(p) == r]
        s.loc[ps] = rng.permutation(INT_S.loc[ps].to_numpy())
    return s


MUESTRAS = {"todos": D, "sin hijos (no cobran AUH)": D[D.treat == 0],
            "cuentapropistas en t": D[D.cat == "cuentapropista"], "50-70 anios": D[D.age >= 50]}
pd.set_option("display.width", 230)

# ---------------------------------------------------------------- (A) intensidad x etapa
FIL = []
for nom, w in MUESTRAS.items():
    r, V, nm, cols = estimar(w)
    obs = np.array([r[c][0] for c in cols])
    if nom in ("todos", "sin hijos (no cobran AUH)"):
        sims = []
        for _ in range(NPERM):
            s = permutar_en_region()
            rr, _, _, _ = estimar(w, intens=w.prov.map(s))
            sims.append([rr[c][0] for c in cols])
        sims = np.array(sims)
        pri = [np.mean(np.abs(sims[:, i]) >= abs(obs[i]) - 1e-12) for i in range(len(cols))]
    else:
        pri = [np.nan] * len(cols)
    fila = [nom, len(w)]
    for i, c in enumerate(cols):
        fila += [100 * r[c][0], r[c][2], pri[i]]
    FIL.append(fila)
    print("  listo (A):", nom)
DA = pd.DataFrame(FIL, columns=["muestra", "N"] + [x for e in ETAPAS for x in (e + "_pp", e + "_p_cluster", e + "_p_RI")])
print("\n(A) Efecto de 1 desvio mas de expansion de PNC 2007-2014 (= %.2f PNC cada 100 hab.), dentro de cada region,"
      " contra 2004-2006 (pp de transicion a formal)\n" % INT.std(), DA.round(3).to_string(index=False))

# event study
ES = {}
for nom in ("todos", "sin hijos (no cobran AUH)"):
    w = MUESTRAS[nom]
    r, V, nm, cols = estimar(w, modo="anios")
    pre = [c for c in cols if int(c[2:]) < REF]
    idx = [nm.index(c) for c in pre]
    th = np.array([r[c][0] for c in pre])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pre)
    ES[nom] = pd.DataFrame({"panel": [int(c[2:]) for c in cols], "coef_pp": [100 * r[c][0] for c in cols],
                            "ee": [100 * r[c][1] for c in cols], "p": [r[c][2] for c in cols]})
    print("\nEvent study (%s), ref. %d; tendencias previas 2004-2005: p = %.3f\n" % (nom, REF, stats.f.sf(F, len(pre), 23)),
          ES[nom].round(3).to_string(index=False))

# ---------------------------------------------------------------- (B) flujo anual con placebo
FB = []
for nom, w in MUESTRAS.items():
    g = w[w.dpnc_lead.notna()]
    for x, extra in (("dpnc", []), ("dpnc_lead", []), ("dpnc", ["dpnc_lead"])):
        r, _, _ = mco(g, [x] + extra + CTRL + [f for f in FE if g[f].any()], [], y="y", grupo="prov", peso="PONDERA")
        FB.append([nom, x + (" | con placebo" if extra else ""), 100 * r[x][0], 100 * r[x][1], r[x][2], len(g)])
DB = pd.DataFrame(FB, columns=["muestra", "regresor", "pp_por_PNC_c100h", "ee", "p", "N"])
print("\n(B) Altas netas de PNC del anio, con efectos de region x panel\n", DB.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, nom in zip(axs, ES):
    e = pd.concat([ES[nom], pd.DataFrame({"panel": [REF], "coef_pp": [0.0], "ee": [0.0], "p": [np.nan]})]).sort_values("panel")
    ax.errorbar(e.panel, e.coef_pp, yerr=1.96 * e.ee, fmt="o-", color="#5b8fc7", ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axvspan(2007.5, 2014.5, color="#c0632b", alpha=0.08, lw=0)
    ax.set_title(nom, fontsize=10, loc="left")
    ax.set_xticks(range(2004, 2025, 4))
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("pp por 1 desvio de expansion de PNC, ref. %d" % REF)
fig.suptitle("PNC: intensidad de la expansion 2007-2014 dentro de cada region (efectos region x panel, control PBG)",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig25_pnc_intra_region%s.png" % comun.SUFIJO))

guardar({"intensidad_etapas": DA, "event_study_todos": ES["todos"], "event_study_sin_hijos": ES["sin hijos (no cobran AUH)"],
         "flujo_anual": DB, "intensidad_provincias": pd.DataFrame({"prov": INT.index, "region": INT.index.map(REGION_PROV),
                                                                    "aumento_2007_2014": INT.values})},
        "34_pnc_intra_region")
print("\nListo")
