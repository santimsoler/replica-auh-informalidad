# -*- coding: utf-8 -*-
"""Cuanto aumento el ingreso por transferencias de los hogares con AUH con la Tarjeta Alimentar y la
duplicacion, medido dentro de la EPH.

Hogares: con menores de 18, sin ningun miembro con empleo registrado, deciles 1-3 del IPCF (los elegibles).
Por trimestre, 2016-2026:
  - V5 (subsidios del gobierno; hasta 2023 V5_M, que incluye AUH y Tarjeta; desde 2024 V5_01_M, que es
    especificamente AUH + Tarjeta Alimentar), en pesos y en canastas basicas totales del adulto equivalente;
  - cociente V5 / AUH teorica (monto por hijo x min(hijos, 5)): mide cuanto agregan la Tarjeta y otros
    subsidios por encima de la AUH;
  - peso de V5 en el ingreso total familiar (ITF);
  por cantidad de hijos (1, 2, 3 o mas), porque la Tarjeta depende de la composicion del hogar.
Fechas: Tarjeta Alimentar desde dic-2019 (hijos hasta 6 anios), ampliada a 14 anios y pagada junto con la
AUH en 2021; duplicacion de la AUH en 2024 (efectiva desde marzo), con aumentos de la Tarjeta hasta jun-2024.
"""
import os
import numpy as np
import pandas as pd
from comun import DATA, cargar_eph, existe_eph, guardar

auh = pd.read_csv(os.path.join(DATA, "auh", "monto_auh_mensual.csv"), parse_dates=["indice_tiempo"]).set_index(
    "indice_tiempo").auh
cbt = pd.read_csv(os.path.join(DATA, "canasta", "sspm-valores-canasta-basica-alimentos-ca__valores-canasta-basica-"
                  "alimentos-canasta-basica-total-mensual-2016.csv"), parse_dates=["indice_tiempo"]).set_index(
    "indice_tiempo").canasta_basica_total


def promedio_trimestre(s, y, q):
    # los ingresos de la EPH se refieren al mes anterior a la entrevista: meses (inicio-1) a (inicio+1)
    ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
    v = s[(s.index >= ini - pd.DateOffset(months=1)) & (s.index < ini + pd.DateOffset(months=2))]
    return v.mean() if len(v) else np.nan


filas = []
for y in range(2016, 2027):
    for q in (1, 2, 3, 4):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        v5 = d.V5_01_M if d.V5_01_M.notna().any() else d.V5_M
        d["v5"] = pd.to_numeric(v5, errors="coerce").clip(lower=0).fillna(0)
        h = d.groupby("hid").agg(v5=("v5", "sum"), nk=("n_kids", "first"), hf=("hh_formal", "first"),
                                 dec=("DECCFR", "first"), w=("PONDERA", "first"), itf=("ITF", "first"))
        h = h[(h.nk > 0) & (h.hf == 0) & h.dec.between(1, 3) & (h.itf > 0)]
        a, c = promedio_trimestre(auh, y, q), promedio_trimestre(cbt, y, q)
        h["teor"] = a * np.minimum(h.nk, 5)
        h["hijos"] = np.where(h.nk >= 3, "3 o mas", h.nk.astype(int).astype(str))
        for grupo, g in [("todos", h)] + list(h.groupby("hijos")):
            r = g[g.v5 > 0]
            filas.append([y, q, "V5_01_M" if d.V5_01_M.notna().any() else "V5_M", grupo, len(g),
                          100 * np.average(g.v5 > 0, weights=g.w),
                          np.average(r.v5, weights=r.w) if len(r) else np.nan,
                          np.average(r.v5, weights=r.w) / c if len(r) and c == c else np.nan,
                          np.average((r.v5 / r.teor).clip(upper=6), weights=r.w) if len(r) else np.nan,
                          100 * np.average((r.v5 / r.itf).clip(upper=1), weights=r.w) if len(r) else np.nan,
                          a, c])
T = pd.DataFrame(filas, columns=["anio", "trim", "variable", "hijos", "hogares", "pct_que_declara_subsidio",
                                 "subsidio_medio_entre_perceptores", "subsidio_en_cbt", "subsidio_sobre_auh_teorica",
                                 "peso_en_itf_pct", "auh_por_hijo", "cbt_adulto_equiv"])
pd.set_option("display.width", 220)
print(T[T.hijos == "todos"].round(2).to_string(index=False))
# resumen por etapas
T["etapa"] = np.select([T.anio * 10 + T.trim < 20201, T.anio * 10 + T.trim < 20241],
                       ["2016-2019 (sin Tarjeta)", "2020-2023 (con Tarjeta)"], "2024-2026 (duplicacion)")
R = T.groupby(["etapa", "hijos"])[["subsidio_en_cbt", "subsidio_sobre_auh_teorica", "peso_en_itf_pct"]].mean().reset_index()
print("\nPromedio por etapa\n", R.round(2).to_string(index=False))
guardar({"por_trimestre": T, "por_etapa": R}, "14_tarjeta_alimentar_eph")
print("\nListo")
