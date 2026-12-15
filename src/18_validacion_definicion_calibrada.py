# -*- coding: utf-8 -*-
"""Validacion de la definicion calibrada con monotributistas contra lo que declaran los independientes en la
EPH rediseniada (2024T1 en adelante: PP05I = 1 monotributista, 3 autonomo).

1. Nivel provincial: fraccion de cuentapropistas formales segun la regla calibrada (cupo de monotributistas
   por provincia asignado a los de mayor P21) contra la fraccion que declara aportar (promedio de trimestres).
2. Nivel individual: acierto, sensibilidad (declarados que la regla clasifica formales), especificidad y
   precision, para la regla calibrada y para el umbral de Garganta y Gasparini.
"""
import numpy as np
import pandas as pd
from comun import cargar_eph, existe_eph, guardar

filas, provs = [], []
for y in (2024, 2025, 2026):
    for q in (1, 2, 3, 4):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        cp = d[(d.ESTADO == 1) & (d.CAT_OCUP == 2) & d.PP05I.notna()].copy()
        cp["declara"] = cp.PP05I.isin([1, 3]).astype(int)
        w = cp.PONDERA
        for defn in ("formal_calib", "formal_gg"):
            x = cp[defn]
            filas.append([y, q, defn, np.average(x, weights=w), np.average(cp.declara, weights=w),
                          np.average(x == cp.declara, weights=w),
                          np.average(x[cp.declara == 1], weights=w[cp.declara == 1]),
                          np.average(1 - x[cp.declara == 0], weights=w[cp.declara == 0]),
                          np.average(cp.declara[x == 1], weights=w[x == 1])])
        g = cp.groupby("prov").apply(lambda z: pd.Series({
            "declara_monotributo_o_autonomo": np.average(z.declara, weights=z.PONDERA),
            "formal_calibrada": np.average(z.formal_calib, weights=z.PONDERA),
            "formal_gg": np.average(z.formal_gg, weights=z.PONDERA), "cupo_s": z.s_calib.iloc[0]}))
        provs.append(g)
IND = pd.DataFrame(filas, columns=["anio", "trim", "definicion", "tasa_formal", "tasa_declarada", "acierto",
                                   "sensibilidad", "especificidad", "precision"])
RES_IND = IND.groupby("definicion")[IND.columns[3:]].mean().reset_index()
PROV = pd.concat(provs).groupby(level=0).mean().reset_index().rename(columns={"index": "prov"})
corr = pd.DataFrame({"comparacion": ["calibrada vs declarada", "G&G vs declarada"],
                     "correlacion_provincial": [PROV.declara_monotributo_o_autonomo.corr(PROV.formal_calibrada),
                                                PROV.declara_monotributo_o_autonomo.corr(PROV.formal_gg)]})
pd.set_option("display.width", 200)
print("Nivel individual (promedio de trimestres 2024-2026)\n", RES_IND.round(3).to_string(index=False))
print("\nNivel provincial\n", PROV.round(3).sort_values("declara_monotributo_o_autonomo").to_string(index=False))
print("\n", corr.round(3).to_string(index=False))
guardar({"individual": RES_IND, "individual_por_trimestre": IND, "provincial": PROV, "correlacion": corr},
        "18_validacion_definicion_calibrada")
print("\nListo")
