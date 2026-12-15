# -*- coding: utf-8 -*-
"""Efecto sustitucion por provincia: dependientes privados + monotributistas por habitante, mayo 2023-2026.

Datos: aportantes por regimen y jurisdiccion (BESS, cuadro 1.1; mayo de cada anio). Mayo de 2023 es anterior a
la duplicacion de la AUH (efectiva desde marzo de 2024); mayo de 2024 queda dos meses despues.
Resultados, cada 100 habitantes (poblacion proyectada del anio):
  registro_privado = dependientes privados (regimen general + casas particulares) + monotributistas
  y por separado: dependientes privados, monotributistas, monotributistas sociales, autonomos.
Exposicion (fija, previa): menores en hogares sin empleo registrado (EPH 2022-23), PNC por invalidez cada 100
habitantes (2023) y titulares de AUH cada 100 habitantes (mayo de 2024).
1. Event study: y_pt = a_p + d_t + sum_k b_k * z_p * 1[anio = k], referencia 2023; y la version con un solo
   post (2025-2026). Errores agrupados por provincia y wild bootstrap.
2. Las 5 provincias mas pobres (con mas PNC y AUH) frente a las 5 mas ricas: diferencia en diferencias
   2023 contra 2025-2026, con inferencia por aleatorizacion (252 asignaciones).
Advertencia: en 2025 el monotributo social cayo de 688 mil a 240 mil aportantes por un reempadronamiento.
"""
import itertools
import numpy as np
import pandas as pd
from comun import (aportantes_por_regimen, poblacion, exposicion_eph, pnc_invalidez, titulares_auh, mco_fe,
                   demean, guardar)

A = aportantes_por_regimen()
pob = poblacion().set_index(["prov", "anio"]).poblacion
A["pob"] = [pob[(p, a)] for p, a in zip(A.prov, A.anio)]
A["dep_priv"] = A.priv_general + A.casas_part
A["registro_privado"] = A.dep_priv + A.monotributo
RES = ["registro_privado", "dep_priv", "monotributo", "monotributo_social", "autonomos"]
for c in RES:
    A[c + "_100"] = 100 * A[c] / A.pob
    A["l_" + c] = np.log(A[c])

pob23 = pob.xs(2023, level="anio")
pnc = pnc_invalidez().query("anio == 2023").set_index("prov").pnc_inv
EXPO = {"menores sin empleo registrado (EPH 2022-23)": exposicion_eph(),
        "PNC cada 100 hab. (2023)": 100 * pnc / pob23,
        "titulares AUH cada 100 hab. (may-2024)": 100 * titulares_auh(2024) / pob.xs(2024, level="anio")}
A["fe_anio"] = A.anio.astype(str)
filas = []
for elab, e in EXPO.items():
    z = (e - e.mean()) / e.std()
    A["z"] = A.prov.map(z)
    for k in (2024, 2025, 2026):
        A["z_%d" % k] = A.z * (A.anio == k)
    A["z_post"] = A.z * (A.anio >= 2025)
    for c in RES:
        for y, unidad in ((c + "_100", "cada 100 hab."), ("l_" + c, "log")):
            tab, n, G = mco_fe(A, y, ["z_2024", "z_2025", "z_2026"], ["prov", "fe_anio"], ["z_2024", "z_2025", "z_2026"])
            for _, r in tab.iterrows():
                filas.append([elab, c, unidad, "event study " + r.variable[-4:], *r.iloc[1:].tolist(), n])
            tab, n, G = mco_fe(A[A.anio != 2024], y, ["z_post"], ["prov", "fe_anio"], ["z_post"])
            filas.append([elab, c, unidad, "2025-26 vs 2023", *tab.iloc[0, 1:].tolist(), n])
T = pd.DataFrame(filas, columns=["exposicion", "resultado", "unidad", "coeficiente", "coef_por_1DE", "ee_cluster_prov",
                                 "p_cluster", "p_wild", "N"])
pd.set_option("display.width", 220)
print(T[(T.resultado == "registro_privado") | (T.coeficiente == "2025-26 vs 2023")].round(4).to_string(index=False))

# ---------------------------------------------------------------- 5 mas pobres vs 5 mas ricas
TRAT = ["santiago del estero", "chaco", "formosa", "misiones", "corrientes"]
CTRL = ["tierra del fuego", "caba", "santa cruz", "santa fe", "chubut"]
G10 = A[A.prov.isin(TRAT + CTRL) & (A.anio != 2024)].reset_index(drop=True)
post = (G10.anio >= 2025).values.astype(float)


def did(d, y, trat):
    t = d.prov.isin(trat).values.astype(float)
    M = demean(np.column_stack([d[y].values, t * post]), [d.prov.values, d.anio.values])
    return np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0][0]


g5 = []
for c in RES:
    for y in (c + "_100", "l_" + c):
        b = did(G10, y, TRAT)
        dist = np.array([did(G10, y, list(s)) for s in itertools.combinations(TRAT + CTRL, 5)])
        g5.append([c, "cada 100 hab." if y.endswith("_100") else "log", b, (np.abs(dist) >= abs(b) - 1e-12).mean()])
G5 = pd.DataFrame(g5, columns=["resultado", "unidad", "dif_en_dif_pobres_vs_ricas", "p_aleatorizacion"])
print("\n5 mas pobres vs 5 mas ricas (2025-26 vs 2023)\n", G5.round(4).to_string(index=False))
NIV = A[A.prov.isin(TRAT + CTRL)].assign(grupo=lambda d: np.where(d.prov.isin(TRAT), "pobres (5)", "ricas (5)"))
NIV = NIV.groupby(["grupo", "anio"])[[c + "_100" for c in RES]].mean().reset_index()
print("\nNiveles cada 100 habitantes\n", NIV.round(2).to_string(index=False))
guardar({"exposicion_continua": T, "pobres_vs_ricas": G5, "niveles_grupos": NIV,
         "aportantes": A.drop(columns=[c for c in A.columns if c.startswith("z")])}, "15_sustitucion_registro_provincias")
print("\nListo")
