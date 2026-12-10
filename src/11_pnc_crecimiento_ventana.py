# -*- coding: utf-8 -*-
"""Heterogeneidad con las 24 provincias: crecimiento de las PNC y crecimiento del empleo formal de la
poblacion de bajos ingresos, en ventanas moviles.

Pregunta: en las provincias donde mas crecieron las PNC en un periodo, crecio menos el empleo formal de los
pobres en ese mismo periodo?

Datos: panel provincia-anio armado por 09_pnc_bajos_ingresos.py (EPH, personas de 18 a 64 anios de los
deciles 1-3; 2004-2024 sin 2020; PNC por invalidez cada 100 hab.; VAB predicho de la CEPAL).

Para cada ventana [a, a+k] (k = 3 y 5 anios, solo si ambos anios tienen EPH):
    D emp_formal_p = alfa + beta_a * D PNC_p + gamma * D log VAB predicho_p + e_p      (24 provincias)
Inferencia: errores robustos (HC1) y aleatorizacion (999 permutaciones del D PNC entre provincias).
Se grafica beta_a segun el anio inicial de la ventana. La hipotesis predice beta < 0 en las ventanas de la
expansion (2004-2015) y de la reexpansion (2019-2024).

Estimacion conjunta: se apilan todas las ventanas de k anios y se estima beta con efectos fijos de ventana
(shocks comunes) y, en otra version, tambien de provincia (tendencia propia de cada provincia); errores
agrupados por provincia y wild bootstrap.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from comun import RES, SUFIJO, mco_fe, guardar, REGION_PROV

rng = np.random.default_rng(2026)
D = pd.read_csv(os.path.join(RES, "09_pnc_bajos_ingresos%s__datos_provincia_anio.csv" % SUFIJO))
W = D.set_index(["prov", "anio"])
ANIOS = sorted(D.anio.unique())


def dif(a0, a1):
    x0, x1 = W.xs(a0, level="anio"), W.xs(a1, level="anio")
    c = x0.index.intersection(x1.index)
    return pd.DataFrame({"d_emp_formal": x1.emp_formal[c] - x0.emp_formal[c],
                         "d_informalidad": x1.informalidad[c] - x0.informalidad[c],
                         "d_pnc": x1.pnc100[c] - x0.pnc100[c],
                         "d_vab_pred": x1.l_vab_pred[c] - x0.l_vab_pred[c],
                         "n": (x0.n_eph[c] + x1.n_eph[c]) / 2}).reset_index()


def hc1(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    XtX = np.linalg.inv(X.T @ X)
    n, k = X.shape
    V = XtX @ (X.T * u ** 2) @ X @ XtX * n / (n - k)
    return b, np.sqrt(np.diag(V)), n - k


filas, apilado = [], []
for k in (3, 5):
    for a0 in ANIOS:
        a1 = a0 + k
        if a1 not in ANIOS:
            continue
        d = dif(a0, a1)
        d["ventana"], d["k"] = "%d-%d" % (a0, a1), k
        apilado.append(d)
        for y in ("d_emp_formal", "d_informalidad"):
            X = np.column_stack([np.ones(len(d)), d.d_pnc, d.d_vab_pred])
            b, se, gl = hc1(d[y].values, X)
            perm = [hc1(d[y].values, np.column_stack([np.ones(len(d)), rng.permutation(d.d_pnc.values),
                                                       d.d_vab_pred]))[0][1] for _ in range(999)]
            p_ri = (np.sum(np.abs(perm) >= abs(b[1])) + 1) / 1000
            filas.append([y, k, a0, a1, d.d_pnc.mean(), d.d_pnc.std(), b[1], se[1],
                          2 * stats.t.sf(abs(b[1] / se[1]), gl), p_ri, b[1] * d.d_pnc.std(), len(d)])
R = pd.DataFrame(filas, columns=["resultado_pp", "k_anios", "desde", "hasta", "d_pnc_medio", "d_pnc_de", "beta",
                                 "ee_hc1", "p_hc1", "p_aleatorizacion", "efecto_1DE_pp", "provincias"])


def etapa(a0, a1):
    if a1 <= 2015:
        return "expansion (ventanas dentro de 2004-2015)"
    if a0 >= 2015 and a1 <= 2019:
        return "meseta (2015-2019)"
    if a0 >= 2019:
        return "reexpansion (2019-2024)"
    return "mixta"


R["etapa"] = [etapa(a, b) for a, b in zip(R.desde, R.hasta)]
pd.set_option("display.width", 220)
print("Ventanas moviles (empleo formal)\n",
      R[R.resultado_pp == "d_emp_formal"].round(3).to_string(index=False))

# ---------------------------------------------------------------- estimacion conjunta (ventanas apiladas)
A = pd.concat(apilado, ignore_index=True)
A["etapa"] = [etapa(*map(int, v.split("-"))) for v in A.ventana]
A["region_ventana"] = A.prov.map(REGION_PROV) + "_" + A.ventana
conj = []
for k in (3, 5):
    for et_lab, filtro in (("todas las ventanas", lambda d: d),
                           ("expansion", lambda d: d[d.etapa.str.startswith("expansion")]),
                           ("reexpansion", lambda d: d[d.etapa.str.startswith("reexpansion")])):
        d = filtro(A[A.k == k]).reset_index(drop=True)
        if d.ventana.nunique() < 2:
            continue
        for y in ("d_emp_formal", "d_informalidad"):
            for lab, fes, pw in (("EF ventana", ["ventana"], None),
                                 ("EF ventana, ponderado por casos EPH", ["ventana"], "n"),
                                 ("EF region x ventana", ["region_ventana"], None),
                                 ("EF ventana + EF provincia", ["ventana", "prov"], None)):
                tab, n, G = mco_fe(d, y, ["d_pnc", "d_vab_pred"], fes, ["d_pnc"], peso=pw)
                conj.append([y, k, et_lab, lab, *tab.iloc[0, 1:].tolist(), d.ventana.nunique(), n, G])
C = pd.DataFrame(conj, columns=["resultado_pp", "k_anios", "ventanas", "especificacion", "beta", "ee_cluster_prov",
                                "p_cluster", "p_wild", "n_ventanas", "N", "provincias"])
print("\nEstimacion conjunta (ventanas apiladas)\n", C.round(3).to_string(index=False))
guardar({"ventanas": R, "conjunta": C, "diferencias": A}, "11_pnc_crecimiento_ventana")
print("\nListo: results/11_pnc_crecimiento_ventana.xlsx")
