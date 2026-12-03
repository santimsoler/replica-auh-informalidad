# -*- coding: utf-8 -*-
"""Heterogeneidad provincial con datos administrativos: empleo asalariado registrado privado
(OEDE/SIPA), trimestral, 24 jurisdicciones.

Exposicion de cada provincia a la AUH (estandarizada):
  - cobertura de AUH: titulares AUH / (AUH + relacion de dependencia + monotributo), BESS
  - pobreza: ingreso per capita familiar relativo a la media nacional (EPH), con signo invertido

A. Duplicacion 2024: log(empleo)_pt = a_{p, trimestre del anio} + d_t + b * z_p x post_t
   (2016T1-ultimo trimestre, sin 2020; post desde 2024T2). Total y sin construccion.
B. Medidas de la AUH 2009-2024 (2004T1-ultimo trimestre, sin 2020): un escalon por medida
   interactuado con la exposicion; cada coeficiente es el cambio incremental tras esa medida.
C. Event study anual de la duplicacion (referencia 2023).
Errores agrupados por provincia y p-valores de wild cluster bootstrap.
"""
import numpy as np
import pandas as pd
from comun import (oede_trimestral, cobertura_auh, ingreso_relativo_eph, exposicion_eph, mco_fe, PROVS, guardar,
                   existe_eph, cargar_eph)

OE = oede_trimestral()
cob = cobertura_auh()
ing = ingreso_relativo_eph()
pre = exposicion_eph()
EXPO = pd.concat([cob, ing, pre], axis=1)
EXPO["z_cobertura"] = (cob - cob.mean()) / cob.std()
EXPO["z_pobreza"] = -(ing - ing.mean()) / ing.std()
EXPO["z_previa"] = (pre - pre.mean()) / pre.std()    # menores en hogares sin empleo registrado, EPH 2022-23
ultimo = max(zip(OE.anio, OE.trim))
print("OEDE hasta %dT%d | cobertura AUH: %s | correlacion cobertura-ingreso: %.2f"
      % (ultimo[0], ultimo[1], cob.attrs.get("periodo"), EXPO[["cobertura_auh", "ingreso_relativo"]].corr().iloc[0, 1]))

P = OE[(OE.anio != 2020)].merge(EXPO, left_on="prov", right_index=True)
P["t"] = list(zip(P.anio, P.trim))
P["tlab"] = P.anio.astype(str) + "T" + P.trim.astype(str)
P["fe_estac"] = P.prov + "|q" + P.trim.astype(str)
P["ly"] = np.log(P.empleo)
P["ly_sc"] = np.log(P.empleo_sin_constr)
P["tend"] = P.anio + (P.trim - 1) / 4
for pr in PROVS[1:]:
    P["tr_" + pr] = (P.prov == pr) * (P.tend - 2004)
TR = ["tr_" + pr for pr in PROVS[1:]]
FE = ["fe_estac", "tlab"]

# ---------------------------------------------------------------- A. duplicacion 2024
A = P[P.anio >= 2016].copy()
A["post"] = (A.t >= (2024, 2)).astype(int)
filas = []
for expo in ("z_cobertura", "z_previa", "z_pobreza"):
    A["x"] = A.post * A[expo]
    for y, lab in (("ly", "empleo total"), ("ly_sc", "sin construccion")):
        tab, n, G = mco_fe(A.dropna(subset=[y]), y, ["x"], FE, ["x"])
        filas.append([expo, lab, *tab.iloc[0, 1:].tolist(), n, G])
TA = pd.DataFrame(filas, columns=["exposicion", "resultado", "coef", "ee_cluster_prov", "p_cluster", "p_wild",
                                  "N", "provincias"])
print("\nA. Duplicacion 2024 (log empleo por 1 DE de exposicion)\n", TA.round(4).to_string(index=False))

# ---------------------------------------------------------------- B. medidas 2009-2024
MEDIDAS = [("creacion AUH (dic-2009)", (2010, 1)), ("AUE embarazo (may-2011)", (2011, 2)),
           ("movilidad automatica Ley 27.160 (jul-2015)", (2015, 3)),
           ("Tarjeta Alimentar (2020-21)", (2021, 1)), ("duplicacion (mar-2024)", (2024, 2))]
B = P[P.anio >= 2004].copy()
filas = []
for expo in ("z_cobertura", "z_previa", "z_pobreza"):
    xs = []
    for i, (nom, t0) in enumerate(MEDIDAS):
        B["m%d" % i] = B[expo] * (B.t >= t0)
        xs.append("m%d" % i)
    for lab, extra in (("EF", []), ("EF + tendencias provinciales", TR)):
        tab, n, G = mco_fe(B, "ly", xs + extra, FE, xs)
        for i, row in tab.iterrows():
            filas.append([expo, lab, MEDIDAS[i][0], *row.iloc[1:].tolist(), n, G])
TB = pd.DataFrame(filas, columns=["exposicion", "especificacion", "medida", "coef", "ee_cluster_prov",
                                  "p_cluster", "p_wild", "N", "provincias"])
print("\nB. Medidas de la AUH\n", TB.round(4).to_string(index=False))

# ---------------------------------------------------------------- C. event study anual
anios = [a for a in sorted(A.anio.unique()) if a != 2023]
xs = []
for a in anios:
    A["ev%d" % a] = A.z_cobertura * (A.anio == a)
    xs.append("ev%d" % a)
tab, _, _ = mco_fe(A, "ly", xs, FE, xs, boot=False)
tab["anio"] = anios
TC = tab[["anio", "coef", "ee_cluster_prov", "p_cluster"]]
print("\nC. Event study (cobertura AUH x anio, ref. 2023)\n", TC.round(4).to_string(index=False))

# ---------------------------------------------------------------- D. tasa de informalidad provincial (EPH)
# Proporcion de asalariados sin descuento jubilatorio y de ocupados no registrados por provincia y
# trimestre (T1 y T2 2019-2026, ponderada con PONDERA); efectos fijos provincia x trimestre y periodo.
fil = []
for y in range(2019, 2027):
    if y == 2020:
        continue
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        d = d[(d.ESTADO == 1) & d.prov.notna()]
        asal = d[d.CAT_OCUP == 3]
        r1 = asal.groupby("prov").apply(lambda x: np.average(x.PP07H != 1, weights=x.PONDERA))
        r2 = d.groupby("prov").apply(lambda x: np.average(x.formal == 0, weights=x.PONDERA))
        for pr in r1.index:
            fil.append((pr, y, q, 100 * r1[pr], 100 * r2[pr]))
IE = pd.DataFrame(fil, columns=["prov", "anio", "trim", "informalidad_asalariados", "informalidad_ocupados"])
IE = IE.merge(EXPO, left_on="prov", right_index=True)
IE["t"] = list(zip(IE.anio, IE.trim))
IE["tlab"] = IE.anio.astype(str) + "T" + IE.trim.astype(str)
IE["fe_estac"] = IE.prov + "|q" + IE.trim.astype(str)
IE["post"] = (IE.t >= (2024, 2)).astype(int)
filas = []
for expo in ("z_cobertura", "z_previa", "z_pobreza"):
    IE["x"] = IE.post * IE[expo]
    for yv in ("informalidad_asalariados", "informalidad_ocupados"):
        tab, n, G = mco_fe(IE, yv, ["x"], FE, ["x"])
        filas.append([expo, yv, *tab.iloc[0, 1:].tolist(), n, G])
TD = pd.DataFrame(filas, columns=["exposicion", "resultado_pp", "coef", "ee_cluster_prov", "p_cluster", "p_wild",
                                  "N", "provincias"])
print("\nD. Tasa de informalidad provincial EPH (puntos porcentuales por 1 DE de exposicion)\n",
      TD.round(4).to_string(index=False))

# indice descriptivo: empleo total (2023 = 100) por mitad de cobertura
P["grupo"] = np.where(P.cobertura_auh > P.cobertura_auh.median(), "cobertura AUH alta", "cobertura AUH baja")
idx = P[P.anio >= 2016].groupby(["grupo", "anio", "trim"]).empleo.sum().reset_index()
base = idx[idx.anio == 2023].groupby("grupo").empleo.mean()
idx["indice_2023_100"] = 100 * idx.empleo / idx.grupo.map(base)
EX = EXPO.reset_index().rename(columns={"index": "prov"})
guardar({"duplicacion_2024": TA, "medidas_auh": TB, "event_study": TC, "informalidad_eph": TD, "indice_empleo": idx,
         "exposicion": EX},
        "04_panel_provincial")
print("\nListo: results/04_panel_provincial.xlsx")
