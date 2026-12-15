# -*- coding: utf-8 -*-
"""PNC por invalidez, dentro de cada region: (1) la reexpansion del gobierno de Alberto Fernandez (2019-2023) y
(2) el grupo que gana menos de un salario minimo.

Reglas: las del script 34 (G&G sin condicion de hijos; FORMALIDAD=calib CALIB_ML=1; formal en t+1; efectos de
region x panel y de provincia; control por crecimiento del producto provincial; errores por provincia e
inferencia por aleatorizacion permutando la exposicion dentro de cada region).

1. Periodo de Alberto Fernandez (dic-2019 a dic-2023). Las PNC por invalidez pasan de 1,04 millones (2019) a
   1,21 millones (2023), de nuevo con expansion desigual entre provincias.
   Exposicion: aumento de PNC cada 100 hab. entre 2019 y 2023, estandarizado.
   Paneles: pre 2016-2019 (referencia 2019; el de 2019 es 2019T1 -> 2020T1), post 2022 y 2023 (gobierno de
   Fernandez) y 2024 (despues). Los paneles que empiezan en 2020 y 2021 se excluyen por la pandemia.
2. Menos de un salario minimo: personas con ingreso de la ocupacion principal en t (P21) menor que el SMVM del
   trimestre (incluye a los desocupados, con P21 = 0). Es el grupo para el que la PNC (70% del haber minimo)
   pesa mas frente a lo que gana. Se estima en el disenio completo 2004-2024 (expansion 2007-2014, script 34) y
   en el de Alberto; como contraste, el grupo de 1 SMVM o mas.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, pnc_invalidez, poblacion, mco, guardar, FIG, REGION_PROV, DATA

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"
NPERM = 499
rng = np.random.default_rng(2026)

P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
W = P.pivot(index="prov", columns="anio", values="pnc100")
std = lambda s: (s - s.mean()) / s.std()
INT_K = std(W[2014] - W[2007])
INT_A = std(W[2023] - W[2019])
print("Aumento de PNC cada 100 hab. 2019-2023 por provincia\n",
      pd.DataFrame({"region": W.index.map(REGION_PROV), "2007-2014": (W[2014] - W[2007]).round(2),
                    "2019-2023": (W[2023] - W[2019]).round(2)}).sort_values(["region", "2019-2023"]).to_string())
print("Correlacion entre las dos expansiones: %.2f" % np.corrcoef(W[2014] - W[2007], W[2023] - W[2019])[0, 1])

s = pd.read_csv(os.path.join(DATA, "smvm", "smvm_mensual.csv"), parse_dates=["indice_tiempo"]).set_index("indice_tiempo")
SMVM = s.salario_minimo_vital_movil_mensual.groupby([s.index.year, (s.index.month - 1) // 3 + 1]).mean()

D = paneles_gg(desde=2004, hasta=2024)
D = D[D.crec_pbg.notna()].copy()
D["region_p"] = D.prov.map(REGION_PROV)
D["smvm"] = [SMVM.get((a, q), np.nan) for a, q in zip(D.anio, D.q)]
D["p21_t"] = pd.to_numeric(D.P21, errors="coerce").fillna(0).clip(lower=0)
D["bajo_smvm"] = (D.p21_t < D.smvm).astype(int)
print("\nMenos de 1 SMVM en t: %.1f%% de la muestra (ponderado)" % (100 * np.average(D.bajo_smvm, weights=D.PONDERA)))
CTRL = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]


def preparar(w):
    w = w.copy()
    fe = []
    regiones, anios, provs = sorted(w.region_p.unique()), sorted(w.anio.unique()), sorted(w.prov.unique())
    for r in regiones:
        for a in anios:
            if (r, a) != (regiones[0], anios[0]):
                c = "ra_%s_%d" % (r[:6], a)
                w[c] = ((w.region_p == r) & (w.anio == a)).astype(int)
                fe.append(c)
    for pr in provs[1:]:
        c = "pv_" + pr.replace(" ", "_")
        w[c] = (w.prov == pr).astype(int)
        fe.append(c)
    return w, fe


def estimar(w, fe, intens, etapas, y="y"):
    X = pd.DataFrame({"I_" + e: intens * (w.etapa == e) for e in etapas}, index=w.index)
    z = pd.concat([w, X], axis=1)
    r, V, nom = mco(z, list(X.columns) + CTRL + [f for f in fe if z[f].any()], [], y=y, grupo="prov", peso="PONDERA")
    return r, V, nom, list(X.columns)


def permutar(INT):
    s = INT.copy()
    for r in set(REGION_PROV.values()):
        ps = [p for p in INT.index if REGION_PROV.get(p) == r]
        s.loc[ps] = rng.permutation(INT.loc[ps].to_numpy())
    return s


def disenio(w, INT, etapas, ri=True):
    w, fe = preparar(w)
    r, V, nm, cols = estimar(w, fe, w.prov.map(INT), etapas)
    obs = np.array([r[c][0] for c in cols])
    if ri:
        sims = np.array([[rr[c][0] for c in cols] for rr in
                         (estimar(w, fe, w.prov.map(permutar(INT)), etapas)[0] for _ in range(NPERM))])
        pri = [np.mean(np.abs(sims[:, i]) >= abs(obs[i]) - 1e-12) for i in range(len(cols))]
    else:
        pri = [np.nan] * len(cols)
    base = 100 * np.average(w.y, weights=w.PONDERA)
    return [(c[2:], 100 * r[c][0], 100 * r[c][1], r[c][2], pri[i]) for i, c in enumerate(cols)], base, len(w)


def event_study(w, INT, ref):
    w, fe = preparar(w)
    anios = sorted(w.anio.unique())
    X = pd.DataFrame({"I_%d" % a: w.prov.map(INT) * (w.anio == a) for a in anios if a != ref}, index=w.index)
    z = pd.concat([w, X], axis=1)
    r, V, nom = mco(z, list(X.columns) + CTRL + [f for f in fe if z[f].any()], [], y="y", grupo="prov", peso="PONDERA")
    pre = [c for c in X.columns if int(c[2:]) < ref]
    idx = [nom.index(c) for c in pre]
    th = np.array([r[c][0] for c in pre])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pre)
    return (pd.DataFrame({"panel": [int(c[2:]) for c in X.columns], "coef_pp": [100 * r[c][0] for c in X.columns],
                          "ee": [100 * r[c][1] for c in X.columns], "p": [r[c][2] for c in X.columns]}),
            stats.f.sf(F, len(pre), 23))


pd.set_option("display.width", 230)
FIL, ESS = [], {}
# ---------------------------------------------------------------- 1. Alberto Fernandez
A = D[D.anio.isin([2016, 2017, 2018, 2019, 2022, 2023, 2024])].copy()
A["etapa"] = np.select([A.anio <= 2019, A.anio <= 2023], ["pre", "Fernandez 2022-23"], "despues 2024")
ET_A = ["Fernandez 2022-23", "despues 2024"]
for nom, w, ri in (("todos", A, True), ("sin hijos (no cobran AUH)", A[A.treat == 0], True),
                   ("menos de 1 SMVM", A[A.bajo_smvm == 1], True), ("1 SMVM o mas", A[A.bajo_smvm == 0], False),
                   ("menos de 1 SMVM, sin hijos", A[(A.bajo_smvm == 1) & (A.treat == 0)], False)):
    res, base, n = disenio(w, INT_A, ET_A, ri)
    for e, b, se, p, pr in res:
        FIL.append(["Alberto: expansion 2019-2023", nom, e, b, se, p, pr, base, n])
    print("  listo Alberto:", nom)
for nom, w in (("todos", A), ("menos de 1 SMVM", A[A.bajo_smvm == 1])):
    ESS["alberto_" + nom], pF = event_study(w, INT_A, 2019)
    print("\nEvent study Alberto (%s), ref. 2019; tendencias previas 2016-2018: p = %.3f\n" % (nom, pF),
          ESS["alberto_" + nom].round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. menos de 1 SMVM, disenio completo
K = D.copy()
K["etapa"] = np.select([K.anio <= 2006, K.anio == 2007, K.anio <= 2014, K.anio <= 2019],
                       ["pre", "transicion", "expansion", "meseta"], "reexpansion")
ET_K = ["transicion", "expansion", "meseta", "reexpansion"]
for nom, w, ri in (("menos de 1 SMVM", K[K.bajo_smvm == 1], True), ("1 SMVM o mas", K[K.bajo_smvm == 0], False),
                   ("menos de 1 SMVM, sin hijos", K[(K.bajo_smvm == 1) & (K.treat == 0)], True)):
    res, base, n = disenio(w, INT_K, ET_K, ri)
    for e, b, se, p, pr in res:
        FIL.append(["completo: expansion 2007-2014", nom, e, b, se, p, pr, base, n])
    print("  listo completo:", nom)
ESS["completo_menos de 1 SMVM"], pF = event_study(K[K.bajo_smvm == 1], INT_K, 2006)
print("\nEvent study completo (menos de 1 SMVM), ref. 2006; tendencias previas 2004-2005: p = %.3f\n" % pF,
      ESS["completo_menos de 1 SMVM"].round(3).to_string(index=False))

R = pd.DataFrame(FIL, columns=["disenio", "muestra", "etapa", "pp_por_1_desvio", "ee", "p_cluster", "p_RI",
                               "formal_t1_%", "N"])
print("\nEfecto de 1 desvio mas de expansion de PNC dentro de la region (pp de transicion a formal)\n",
      R.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, (k, ref) in zip(axs, (("alberto_todos", 2019), ("alberto_menos de 1 SMVM", 2019), ("completo_menos de 1 SMVM", 2006))):
    e = pd.concat([ESS[k], pd.DataFrame({"panel": [ref], "coef_pp": [0.0], "ee": [0.0], "p": [np.nan]})]).sort_values("panel")
    ax.errorbar(e.panel, e.coef_pp, yerr=1.96 * e.ee, fmt="o-", color="#5b8fc7", ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_title(k.replace("_", ": "), fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("pp por 1 desvio de expansion de PNC")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig26_pnc_alberto_smvm%s.png" % comun.SUFIJO))
guardar({"estimaciones": R, **{"es_" + k[:25]: v for k, v in ESS.items()}}, "35_pnc_alberto_smvm")
print("\nListo")
