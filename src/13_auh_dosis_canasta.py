# -*- coding: utf-8 -*-
"""Dosis real de la AUH (monto por hijo / canasta basica total del adulto equivalente) y formalizacion.

La AUH paso de valer 0,25 canastas en 2016-2017 a 0,14 a fines de 2023 y a 0,29 en 2025. Si el beneficio
desalienta la formalizacion, la brecha entre los grupos con y sin hijos deberia ser mas negativa cuando la AUH
vale mas en terminos reales.

Datos: monto mensual de la AUH (datos.gob.ar, serie 165.1) y canasta basica total del adulto equivalente, GBA
(INDEC, desde abril de 2016; datos.gob.ar, serie 150.1). Paneles trimestrales de la EPH (t, q) -> (t+1, q)
con la muestra de Garganta y Gasparini, 2016-2026; se excluyen los que tocan la pandemia (2020T2 a 2021T1).
La dosis de cada panel es el promedio de AUH / CBT en los 12 meses entre las dos observaciones.

1. Interaccion: y = a + b*con_hijos + EF panel + beta * con_hijos x dosis + controles; dosis en decimas de
   canasta (0,1 = 10% de una CBT). Sin ponderar y con PONDERA; errores agrupados por hogar.
2. Ventana movil: brecha con hijos - sin hijos en cada panel (con controles), su promedio movil de 4 paneles y
   la regresion de la brecha sobre la dosis (una observacion por panel, errores HC1).
Se corre con la definicion legal (por defecto) y con la de los autores (FORMALIDAD=gg).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from comun import DATA, panel_eph, existe_eph, mco, guardar, DEFINICION

auh = pd.read_csv(os.path.join(DATA, "auh", "monto_auh_mensual.csv"), parse_dates=["indice_tiempo"]).set_index(
    "indice_tiempo").auh
cbt = pd.read_csv(os.path.join(DATA, "canasta", "sspm-valores-canasta-basica-alimentos-ca__valores-canasta-basica-"
                  "alimentos-canasta-basica-total-mensual-2016.csv"), parse_dates=["indice_tiempo"]).set_index(
    "indice_tiempo").canasta_basica_total
dosis_m = (auh / cbt).dropna()


def dosis(y, q):
    ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
    v = dosis_m[(dosis_m.index >= ini) & (dosis_m.index < ini + pd.DateOffset(months=12))]
    return v.mean() if len(v) >= 9 else np.nan


PANDEMIA = {(2019, 2), (2019, 3), (2019, 4), (2020, 1), (2020, 2), (2020, 3), (2020, 4)}
paneles = []
for y in range(2016, 2026):
    for q in (1, 2, 3, 4):
        if (y, q) in PANDEMIA or not (existe_eph(y, q) and existe_eph(y + 1, q)):
            continue
        dz = dosis(y, q)
        if dz != dz:
            continue
        d = panel_eph(y, q)
        d["dosis"] = dz
        d["panel"] = "%dT%d" % (y, q)
        paneles.append(d)
D = pd.concat(paneles, ignore_index=True)
CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids"]
D["dosis10"] = 10 * D.dosis                       # en decimas de canasta
D["treat_x_dosis"] = D.treat * D.dosis10
print("Definicion:", DEFINICION, "| paneles:", D.panel.nunique(), "| N:", len(D))

# ---------------------------------------------------------------- 1. interaccion
filas = []
for nombre, cont in (("sin controles", ["treat", "treat_x_dosis"]), ("con controles", ["treat", "treat_x_dosis"] + CTRL)):
    for w in (None, "PONDERA"):
        r, _, _ = mco(D, cont, ["panel"], peso=w)
        filas.append([nombre, w or "sin ponderar", *r["treat_x_dosis"], len(D), D.panel.nunique()])
T1 = pd.DataFrame(filas, columns=["especificacion", "ponderacion", "beta_con_hijos_x_dosis_pp_por_decima_cbt", "ee",
                                  "p", "N", "paneles"])
T1.iloc[:, 2:4] *= 100
print("\n1. Con hijos x dosis (pp por cada 0,1 CBT)\n", T1.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. brecha por panel y ventana movil
br = []
for p, d in D.groupby("panel"):
    r, _, _ = mco(d, ["treat"] + CTRL, [])
    br.append([p, d.dosis.iloc[0], 100 * r["treat"][0], 100 * r["treat"][1], len(d)])
B = pd.DataFrame(br, columns=["panel", "dosis_auh_cbt", "brecha_con_hijos_pp", "ee", "N"])
B["orden"] = B.panel.str[:4].astype(int) * 4 + B.panel.str[-1].astype(int)
B = B.sort_values("orden").reset_index(drop=True)
B["brecha_movil_4"] = B.brecha_con_hijos_pp.rolling(4, min_periods=3).mean()
B["dosis_movil_4"] = B.dosis_auh_cbt.rolling(4, min_periods=3).mean()
X = np.column_stack([np.ones(len(B)), 10 * B.dosis_auh_cbt])
yb = B.brecha_con_hijos_pp.values
b = np.linalg.lstsq(X, yb, rcond=None)[0]
u = yb - X @ b
XtX = np.linalg.inv(X.T @ X)
V = XtX @ (X.T * u ** 2) @ X @ XtX * len(B) / (len(B) - 2)
TS = pd.DataFrame([["brecha por panel sobre dosis", b[1], np.sqrt(V[1, 1]),
                    2 * stats.t.sf(abs(b[1] / np.sqrt(V[1, 1])), len(B) - 2), B.brecha_con_hijos_pp.corr(B.dosis_auh_cbt),
                    len(B)]], columns=["serie", "pp_por_decima_cbt", "ee_hc1", "p", "correlacion", "paneles"])
pd.set_option("display.width", 200)
print("\n2. Brecha por panel\n", B.drop(columns="orden").round(3).to_string(index=False))
print("\n", TS.round(3).to_string(index=False))
guardar({"interaccion": T1, "brecha_por_panel": B.drop(columns="orden"), "serie_temporal": TS,
         "dosis_mensual": dosis_m.rename("auh_sobre_cbt").reset_index()}, "13_auh_dosis_canasta")
print("\nListo")
