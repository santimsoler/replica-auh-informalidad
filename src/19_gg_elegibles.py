# -*- coding: utf-8 -*-
"""Garganta y Gasparini por evento con muestras mas cercanas a la poblacion elegible para la AUH.

Muestra de G&G (do-file de los autores): 18-70 anios, sin discapacidad, sin educacion superior, desocupados o
informales en hogares sin miembros formales, hogar en el 30% mas pobre del ingreso per capita familiar;
tratados = hay algun menor de 18 en el hogar (cualquiera sea el parentesco); ponderan con PONDERA y agrupan
por panel x region. No ponen tope de ingreso individual ni restringen a padres.

Variantes:
  1. G&G (la muestra de siempre)
  2. jefes y conyuges: tratados = jefe o conyuge con hijos propios (CH03 = 3) menores de 18 en el hogar;
     control = jefe o conyuge en un hogar sin menores de 18
  3. = 2 con ingreso laboral individual en t (P21) de hasta 2 salarios minimos (SMVM del trimestre)
  4. = 2 con ingreso laboral individual en t de hasta 3 salarios minimos
(La AUH exige que el ingreso del titular informal no supere 1 SMVM; 2 y 3 SMVM dejan margen al subregistro de
ingresos y a la AUH misma.)
Para cada variante, la tabla de eventos del script 17 (con panel que cruza la fecha y solo paneles
posteriores), con control de crecimiento del PBG, sin ponderar y con PONDERA.
SMVM: data/smvm/smvm_mensual.csv (datos.gob.ar, serie 57.1); si no esta, solo se corren las variantes 1 y 2.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import panel_eph, existe_eph, mco, guardar, cargar_eph, DATA, DEFINICION

CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids"]
FE = ["NIVEL_ED", "REGION", "anio"]
PANDEMIA = {(2019, 2)} | {(a, q) for a in (2020, 2021) for q in (1, 2)}
EV = {"AUH (nov-2009)": ([2009, 2010], [2010, 2011], [2005, 2006, 2007, 2008]),
      "AF monotributistas (may-2016)": ([2016, 2017], [2016, 2017], [2011, 2012, 2013, 2014]),
      "Tarjeta Alimentar (dic-2019)": ([2019], [2022], [2016, 2017, 2018]),
      "Duplicacion AUH sin SUAF (ene-2024)": ([2023, 2024], [2024, 2025], [2017, 2018, 2019, 2022])}

f_smvm = os.path.join(DATA, "smvm", "smvm_mensual.csv")
SMVM = None
if os.path.exists(f_smvm):
    s = pd.read_csv(f_smvm)
    s["fecha"] = pd.to_datetime(s.iloc[:, 0])
    s = s.set_index("fecha").iloc[:, -1].astype(float)
    SMVM = s.groupby([s.index.year, (s.index.month - 1) // 3 + 1]).mean()

# ---------------------------------------------------------------- paneles
frames = []
for y in range(2004, 2026):
    for q in (1, 2):
        if (y, q) in PANDEMIA or not (existe_eph(y, q) and existe_eph(y + 1, q)):
            continue
        d = panel_eph(y, q)
        base = cargar_eph(y, q)
        hijos = ((base.CH03 == 3) & (base.CH06 < 18)).groupby(base.hid).sum()
        d["hijos_propios"] = d.hid.map(hijos).fillna(0)
        d["smvm"] = SMVM.get((y, q), np.nan) if SMVM is not None else np.nan
        d["y_asal"] = ((d.CAT_OCUP_1 == 3) & (d.formal_1 == 1)).astype(int)
        d["y_cp"] = ((d.CAT_OCUP_1 == 2) & (d.formal_1 == 1)).astype(int)
        frames.append(d)
    for k in [k for k in comun._cache if k[0] < y]:
        del comun._cache[k]
D = pd.concat(frames, ignore_index=True).sort_values(["anio", "q"])
D = D.drop_duplicates(["pid", "anio"], keep="first").reset_index(drop=True)
V = comun.vab_cepal().groupby(["prov", "anio"]).vab.sum().unstack()
V[2025] = V[2024] * 1.044                     # INDEC: PIB 2025 +4,4%
V[2026] = V[2025] * 1.022                     # INDEC: primer semestre 2026 +2,2% interanual
G = np.log(V).diff(axis=1)
D["crec_pbg"] = [100 * G.loc[p, a + 1] if p in G.index else np.nan for p, a in zip(D.prov, D.anio)]
D["treat_x_crec"] = D.treat * D.crec_pbg

# ---------------------------------------------------------------- muestras
jc = D[D.CH03.isin([1, 2]) & ((D.hijos_propios > 0) | (D.n_kids == 0))].copy()
jc["treat"] = (jc.hijos_propios > 0).astype(int)
jc["treat_x_crec"] = jc.treat * jc.crec_pbg
MUESTRAS = {"1. G&G": D, "2. jefes y conyuges con hijos propios": jc}
if SMVM is not None:
    ing = jc.P21.clip(lower=0).fillna(0)
    MUESTRAS["3. = 2, ingreso <= 2 SMVM"] = jc[ing <= 2 * jc.smvm]
    MUESTRAS["4. = 2, ingreso <= 3 SMVM"] = jc[ing <= 3 * jc.smvm]
else:
    print("Sin data/smvm/smvm_mensual.csv: se omiten las variantes con tope de ingreso")

desc = pd.DataFrame([[m, len(d), d.treat.mean(), d.groupby("anio").size().min()] for m, d in MUESTRAS.items()],
                    columns=["muestra", "N", "share_tratados", "N_min_por_panel"])
pd.set_option("display.width", 230)
print("Definicion:", DEFINICION, "\n", desc.round(3).to_string(index=False))

# ---------------------------------------------------------------- eventos
EVT = []
for mu, M in MUESTRAS.items():
    for ev, (cruza, despues, pre) in EV.items():
        for version, post in (("a. con panel que cruza", cruza), ("b. solo paneles posteriores", despues)):
            w = M[M.anio.isin(pre + post)].copy()
            w["post"] = w.anio.isin(post).astype(int)
            w["treat_x_post"] = w.treat * w.post
            for peso in (None, "PONDERA"):
                fila = [mu, ev, version, "PONDERA" if peso else "sin ponderar"]
                for yv in ("y", "y_asal", "y_cp"):
                    r, _, _ = mco(w, ["treat", "post", "treat_x_post", "crec_pbg", "treat_x_crec"] + CTRL, FE,
                                  y=yv, peso=peso)
                    b, se, p = r["treat_x_post"]
                    fila += [100 * b, 100 * se, p]
                EVT.append(fila + [len(w), int(w.treat.sum())])
EVT = pd.DataFrame(EVT, columns=["muestra", "evento", "version", "ponderacion", "did_total_pp", "ee_total", "p_total",
                                 "did_asalariado_pp", "ee_asal", "p_asal", "did_cuentaprop_pp", "ee_cp", "p_cp", "N",
                                 "N_tratados"])
print("\nEventos con control de crecimiento (pp)\n", EVT.round(3).to_string(index=False))
guardar({"eventos": EVT, "muestras": desc}, "19_gg_elegibles")
print("\nListo")
