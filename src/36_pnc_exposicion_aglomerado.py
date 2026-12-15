# -*- coding: utf-8 -*-
"""PNC: exposicion medida en el aglomerado donde vive la muestra, no en la provincia.

Problema: las PNC por invalidez se concentran en las localidades chicas y pobres del interior de cada provincia
(en Corrientes, Goya, Lavalle o San Roque tienen 6 a 10 veces mas turnos de auditoria por adulto que Capital),
pero la EPH solo cubre los grandes aglomerados (Gran Corrientes, Posadas...). La tasa provincial le asigna a la
muestra una exposicion que no tuvo y empuja los coeficientes hacia cero.

Exposicion medida con la propia EPH, en el aglomerado: proporcion de personas de 18 a 59 anios que cobran
jubilacion o pension (V2_M > 0), ponderada con PONDERA, 1er y 2do trimestre. Se corta en 59 para dejar afuera
las jubilaciones por moratoria (mujeres desde 60). A esas edades el aumento de la proporcion lo explican sobre
todo las PNC por invalidez (tambien hay pensiones por fallecimiento, estables en el tiempo).
  Expansion kirchnerista: cambio entre 2006-2007 y 2014-2015 (promedios de dos anios para reducir el ruido).
  Gobierno de Fernandez: cambio entre 2018-2019 y 2023-2024.
Disenio: el de los scripts 34-35 con aglomerados en lugar de provincias: efectos de region x panel y de
aglomerado, control por crecimiento del producto provincial, errores agrupados por aglomerado e inferencia por
aleatorizacion permutando la exposicion entre aglomerados de la misma region (499). Muestra de G&G sin
condicion de hijos; FORMALIDAD=calib CALIB_ML=1.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, cargar_eph, existe_eph, pnc_invalidez, poblacion, mco, guardar, FIG, REGION_PROV

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"
NPERM = 499
rng = np.random.default_rng(2026)

# ---------------------------------------------------------------- exposicion por aglomerado
fil = []
for y in range(2004, 2026):
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        a = d[d.CH06.between(18, 59)]
        a = a.assign(pen=(pd.to_numeric(a.V2_M, errors="coerce") > 0).astype(float))
        g = a.groupby("AGLOMERADO").apply(lambda z: pd.Series({"pen": np.average(z.pen, weights=z.PONDERA),
                                                               "prov": z.prov.iloc[0], "n": len(z)}))
        g["anio"] = y
        fil.append(g.reset_index())
    for k in [k for k in comun._cache if k[0] <= y]:
        del comun._cache[k]
E = pd.concat(fil).groupby(["AGLOMERADO", "anio"]).agg(pen=("pen", "mean"), prov=("prov", "first")).reset_index()
EW = E.pivot(index="AGLOMERADO", columns="anio", values="pen") * 100
prov_ag = E.groupby("AGLOMERADO").prov.first()
m2 = lambda a, b: EW[[a, b]].mean(axis=1)
EXP_K = m2(2014, 2015) - m2(2006, 2007)
EXP_A = m2(2023, 2024) - m2(2018, 2019)
std = lambda s: (s - s.mean()) / s.std()
INT_K, INT_A = std(EXP_K), std(EXP_A)

P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
W = P.pivot(index="prov", columns="anio", values="pnc100")
TAB = pd.DataFrame({"prov": prov_ag, "region": prov_ag.map(REGION_PROV),
                    "pension_18_59_2006_07": m2(2006, 2007).round(2), "pension_18_59_2014_15": m2(2014, 2015).round(2),
                    "cambio_aglomerado": EXP_K.round(2), "cambio_PNC_provincia_2007_14": prov_ag.map(W[2014] - W[2007]).round(2),
                    "cambio_aglomerado_2019_23": EXP_A.round(2)})
pd.set_option("display.width", 230)
print("Proporcion de 18-59 anios que cobra jubilacion o pension, por aglomerado (%)\n",
      TAB.sort_values(["region", "cambio_aglomerado"]).to_string())
print("\nCorrelacion entre el cambio en el aglomerado y el cambio de PNC de su provincia: %.2f"
      % TAB[["cambio_aglomerado", "cambio_PNC_provincia_2007_14"]].corr().iloc[0, 1])

# ---------------------------------------------------------------- panel
D = paneles_gg(desde=2004, hasta=2024)
D = D[D.crec_pbg.notna()].copy()
D["region_p"] = D.prov.map(REGION_PROV)
CTRL = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]
D["cat"] = np.select([D.ESTADO == 2, D.CAT_OCUP == 3, D.CAT_OCUP == 2], ["desocupado", "asalariado", "cuentapropista"], "otro")


def preparar(w):
    w = w.copy()
    fe = []
    regiones, anios, ags = sorted(w.region_p.unique()), sorted(w.anio.unique()), sorted(w.AGLOMERADO.unique())
    for r in regiones:
        for a in anios:
            if (r, a) != (regiones[0], anios[0]):
                c = "ra_%s_%d" % (r[:6], a)
                w[c] = ((w.region_p == r) & (w.anio == a)).astype(int)
                fe.append(c)
    for ag in ags[1:]:
        c = "ag_%d" % ag
        w[c] = (w.AGLOMERADO == ag).astype(int)
        fe.append(c)
    return w, fe


def estimar(w, fe, intens, etapas):
    X = pd.DataFrame({"I_" + e: intens * (w.etapa == e) for e in etapas}, index=w.index)
    z = pd.concat([w, X], axis=1)
    r, V, nom = mco(z, list(X.columns) + CTRL + [f for f in fe if z[f].any()], [], y="y", grupo="AGLOMERADO",
                    peso="PONDERA")
    return r, list(X.columns)


def permutar(INT):
    s = INT.copy()
    reg = prov_ag.map(REGION_PROV)
    for r in reg.dropna().unique():
        ags = [a for a in INT.index if reg.get(a) == r]
        s.loc[ags] = rng.permutation(INT.loc[ags].to_numpy())
    return s


def disenio(w, INT, etapas, ri=True):
    w = w[w.AGLOMERADO.isin(INT.dropna().index)]
    w, fe = preparar(w)
    r, cols = estimar(w, fe, w.AGLOMERADO.map(INT), etapas)
    obs = np.array([r[c][0] for c in cols])
    pri = [np.nan] * len(cols)
    if ri:
        sims = np.array([[rr[c][0] for c in cols] for rr in
                         (estimar(w, fe, w.AGLOMERADO.map(permutar(INT)), etapas)[0] for _ in range(NPERM))])
        pri = [np.mean(np.abs(sims[:, i]) >= abs(obs[i]) - 1e-12) for i in range(len(cols))]
    return [(c[2:], 100 * r[c][0], 100 * r[c][1], r[c][2], pri[i]) for i, c in enumerate(cols)], len(w)


def event_study(w, INT, ref):
    w = w[w.AGLOMERADO.isin(INT.dropna().index)]
    w, fe = preparar(w)
    anios = sorted(w.anio.unique())
    X = pd.DataFrame({"I_%d" % a: w.AGLOMERADO.map(INT) * (w.anio == a) for a in anios if a != ref}, index=w.index)
    z = pd.concat([w, X], axis=1)
    r, V, nom = mco(z, list(X.columns) + CTRL + [f for f in fe if z[f].any()], [], y="y", grupo="AGLOMERADO", peso="PONDERA")
    pre = [c for c in X.columns if int(c[2:]) < ref]
    idx = [nom.index(c) for c in pre]
    th = np.array([r[c][0] for c in pre])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pre)
    return (pd.DataFrame({"panel": [int(c[2:]) for c in X.columns], "coef_pp": [100 * r[c][0] for c in X.columns],
                          "ee": [100 * r[c][1] for c in X.columns], "p": [r[c][2] for c in X.columns]}),
            stats.f.sf(F, len(pre), w.AGLOMERADO.nunique() - 1))


FIL, ESS = [], {}
K = D.copy()
K["etapa"] = np.select([K.anio <= 2006, K.anio == 2007, K.anio <= 2014, K.anio <= 2019],
                       ["pre", "transicion", "expansion", "meseta"], "reexpansion")
ET_K = ["transicion", "expansion", "meseta", "reexpansion"]
for nom, w, ri in (("todos", K, True), ("sin hijos (no cobran AUH)", K[K.treat == 0], True),
                   ("cuentapropistas en t", K[K.cat == "cuentapropista"], False), ("50-70 anios", K[K.age >= 50], False)):
    res, n = disenio(w, INT_K, ET_K, ri)
    FIL += [["expansion 2006/07-2014/15", nom, *x, n] for x in res]
    print("  listo:", nom)
ESS["kirchnerismo"], pk = event_study(K, INT_K, 2006)
print("\nEvent study, exposicion 2006/07-2014/15, ref. 2006; tendencias previas 2004-2005: p = %.3f\n" % pk,
      ESS["kirchnerismo"].round(3).to_string(index=False))

A = D[D.anio.isin([2016, 2017, 2018, 2019, 2022, 2023, 2024])].copy()
A["etapa"] = np.select([A.anio <= 2019, A.anio <= 2023], ["pre", "Fernandez 2022-23"], "despues 2024")
for nom, w, ri in (("todos", A, True), ("sin hijos (no cobran AUH)", A[A.treat == 0], True)):
    res, n = disenio(w, INT_A, ["Fernandez 2022-23", "despues 2024"], ri)
    FIL += [["Fernandez 2018/19-2023/24", nom, *x, n] for x in res]
    print("  listo Fernandez:", nom)
ESS["fernandez"], pa = event_study(A, INT_A, 2019)
print("\nEvent study, exposicion 2018/19-2023/24, ref. 2019; tendencias previas 2016-2018: p = %.3f\n" % pa,
      ESS["fernandez"].round(3).to_string(index=False))

R = pd.DataFrame(FIL, columns=["exposicion", "muestra", "etapa", "pp_por_1_desvio", "ee", "p_cluster", "p_RI", "N"])
print("\nEfecto de 1 desvio mas de aumento de pensionados de 18-59 en el aglomerado (desvio: %.2f pp en la expansion,"
      " %.2f pp con Fernandez)\n" % (EXP_K.std(), EXP_A.std()), R.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axs[0]
ax.scatter(TAB.cambio_PNC_provincia_2007_14, TAB.cambio_aglomerado, color="#5b8fc7", s=22)
for ag, r in TAB.iterrows():
    if r.prov in ("corrientes", "misiones", "chaco", "formosa", "santiago del estero"):
        ax.annotate(r.prov[:12], (r.cambio_PNC_provincia_2007_14, r.cambio_aglomerado), fontsize=7)
ax.set_xlabel("aumento de PNC cada 100 hab. en la provincia, 2007-14")
ax.set_ylabel("aumento de pensionados 18-59 en el aglomerado (pp)")
ax.spines[["top", "right"]].set_visible(False)
for ax, (k, ref) in zip(axs[1:], (("kirchnerismo", 2006), ("fernandez", 2019))):
    e = pd.concat([ESS[k], pd.DataFrame({"panel": [ref], "coef_pp": [0.0], "ee": [0.0], "p": [np.nan]})]).sort_values("panel")
    ax.errorbar(e.panel, e.coef_pp, yerr=1.96 * e.ee, fmt="o-", color="#5b8fc7", ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_title("event study: exposicion " + k, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig27_pnc_aglomerado%s.png" % comun.SUFIJO))
guardar({"exposicion_aglomerado": TAB.reset_index(), "estimaciones": R, "es_kirchnerismo": ESS["kirchnerismo"],
         "es_fernandez": ESS["fernandez"]}, "36_pnc_exposicion_aglomerado")
print("\nListo")
