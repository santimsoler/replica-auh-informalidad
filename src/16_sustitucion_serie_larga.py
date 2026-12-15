# -*- coding: utf-8 -*-
"""Efecto sustitucion por provincia, serie larga 2003-2025: los tres saltos de las transferencias por hijo.

Saltos (fechas de efecto):
  1. Lanzamiento de la AUH: noviembre de 2009 (primer pago completo en 2010).
  2. Tarjeta Alimentar: diciembre de 2019 (hijos de hasta 6 anios) y ampliacion a hijos de hasta 14 anios
     en mayo de 2021; casi duplico el ingreso por hijo de los hogares con AUH.
  3. Duplicacion de la AUH: marzo de 2024.
Resultados (logaritmo por habitante; con efectos fijos de provincia y de anio):
  - dependientes privados (ANSES, BESS por jurisdiccion, cuadro 1.4, promedio anual), 2003-2025;
  - asalariados registrados privados (OEDE/SIPA, promedio de los cuatro trimestres), 2003-2025;
  - monotributo: recaudacion del componente impositivo por provincia (ARCA, anuarios), 2014-2024. No hay
    serie publica de cantidad de monotributistas por provincia antes de 2023; en logaritmos con efectos fijos
    de anio, las subas nacionales de las cuotas se cancelan y queda la evolucion relativa de cada provincia.
Exposicion (fija, previa a la AUH): hogares elegibles para la AUH cada 100 habitantes (EPH 2008, script 12)
y PNC por invalidez cada 100 habitantes (2008); y la comparacion de las 5 provincias mas pobres con las 5 mas
ricas, con inferencia por aleatorizacion (252 asignaciones).
1. Event study: y_pt = a_p + d_t + sum_k b_k * z_p * 1[t = k]; referencia 2008 (2019 para monotributo).
2. Ventanas por salto (3 anios antes contra 3 despues; la duplicacion: 2021-2023 contra 2024-2025):
   y_pt = a_p + d_t + b * z_p * post_t, solo con los anios de la ventana. Variante con region x anio.
La poblacion de 2003-2009 se extrapola hacia atras con la tasa de crecimiento 2010-2015 de cada provincia.
"""
import itertools
import os
import numpy as np
import pandas as pd
from comun import (aportantes_privados, oede_trimestral, monotributo_recaudacion, poblacion, pnc_invalidez,
                   mco_fe, demean, guardar, REGION_PROV, RES, PROVS)

# ---------------------------------------------------------------- poblacion 2003-2025
P = poblacion().query("anio <= 2025")
ext = []
for pr, g in P.groupby("prov"):
    g = g.set_index("anio").poblacion
    tasa = (g[2015] / g[2010]) ** (1 / 5)
    ext += [(pr, a, g[2010] / tasa ** (2010 - a)) for a in range(2003, 2010)]
P = pd.concat([P, pd.DataFrame(ext, columns=P.columns)]).set_index(["prov", "anio"]).poblacion

# ---------------------------------------------------------------- panel
B = aportantes_privados().query("2003 <= anio <= 2025").rename(columns={"aportantes": "dep_bess"})
O = oede_trimestral().query("2003 <= anio <= 2025")
O = O.groupby(["prov", "anio"]).filter(lambda g: len(g) == 4).groupby(["prov", "anio"], as_index=False).empleo.mean()
M = monotributo_recaudacion()
D = B.merge(O.rename(columns={"empleo": "dep_oede"}), on=["prov", "anio"], how="outer").merge(
    M, on=["prov", "anio"], how="outer")
D["pob"] = [P[(p, a)] for p, a in zip(D.prov, D.anio)]
RES_Y = {"dep_bess": "dependientes privados (ANSES)", "dep_oede": "asalariados privados (OEDE/SIPA)",
         "mono_recaud": "monotributo (recaudacion, ARCA)"}
for c in RES_Y:
    D["l_" + c] = np.log(D[c] / D.pob)
D["fe_anio"] = D.anio.astype(str)
D["reg_anio"] = D.prov.map(REGION_PROV) + "_" + D.fe_anio

# ---------------------------------------------------------------- exposicion
auh08 = pd.read_csv(os.path.join(RES, "12_pnc_auh_conjunto__auh_potencial.csv")).set_index("prov").auh100_2008
pnc08 = pnc_invalidez().query("anio == 2008").set_index("prov").pnc_inv * 100 / P.xs(2008, level="anio")
EXPO = {"AUH potencial cada 100 hab. (EPH 2008)": auh08, "PNC cada 100 hab. (2008)": pnc08}
TRAT = ["santiago del estero", "chaco", "formosa", "misiones", "corrientes"]
CTRL = ["tierra del fuego", "caba", "santa cruz", "santa fe", "chubut"]
VENTANAS = {"1. lanzamiento AUH (2006-08 vs 2010-12)": ((2006, 2008), (2010, 2012)),
            "2. Tarjeta Alimentar (2017-19 vs 2020-22)": ((2017, 2019), (2020, 2022)),
            "3. duplicacion AUH (2021-23 vs 2024-25)": ((2021, 2023), (2024, 2025))}
pd.set_option("display.width", 230)

# ---------------------------------------------------------------- 1. event study
ES = []
for elab, e in EXPO.items():
    z = (e - e.mean()) / e.std()
    D["z"] = D.prov.map(z)
    for c in RES_Y:
        d = D[D["l_" + c].notna()].copy()
        ref = 2008 if d.anio.min() < 2008 else 2019
        anios = [a for a in sorted(d.anio.unique()) if a != ref]
        for a in anios:
            d["z_%d" % a] = d.z * (d.anio == a)
        xs = ["z_%d" % a for a in anios]
        tab, n, G = mco_fe(d, "l_" + c, xs, ["prov", "fe_anio"], xs, boot=False)
        for _, r in tab.iterrows():
            ES.append([elab, RES_Y[c], int(r.variable[2:]), ref] + r.iloc[1:].tolist())
ES = pd.DataFrame(ES, columns=["exposicion", "resultado", "anio", "referencia"] + tab.columns[1:].tolist())

# brecha 5 pobres - 5 ricas por anio (en logaritmos, relativa al anio de referencia)
BR = []
for c in RES_Y:
    d = D[D["l_" + c].notna() & D.prov.isin(TRAT + CTRL)]
    ref = 2008 if d.anio.min() < 2008 else 2019
    g = d.assign(pobres=d.prov.isin(TRAT)).groupby(["anio", "pobres"])["l_" + c].mean().unstack()
    gap = g[True] - g[False]
    BR += [[RES_Y[c], a, v - gap[ref], ref] for a, v in gap.items()]
BR = pd.DataFrame(BR, columns=["resultado", "anio", "brecha_pobres_menos_ricas_log", "referencia"])
print("Brecha 5 pobres - 5 ricas (log por habitante, relativa a la referencia)")
print(BR.pivot(index="anio", columns="resultado", values="brecha_pobres_menos_ricas_log").round(3).to_string())

# ---------------------------------------------------------------- 2. ventanas por salto
VT, V5 = [], []
for vlab, ((a0, a1), (b0, b1)) in VENTANAS.items():
    w = D[D.anio.between(a0, b1) & ~D.anio.between(a1 + 1, b0 - 1)].copy()
    w["post"] = (w.anio >= b0).astype(float)
    for c in RES_Y:
        d = w[w["l_" + c].notna()]
        if d.groupby("prov").anio.nunique().min() < (b1 - a0 + 1) - (b0 - a1 - 1) or d[d.post == 0].empty:
            continue
        for elab, e in EXPO.items():
            d = d.assign(zp=d.prov.map((e - e.mean()) / e.std()) * d.post)
            for fes, flab in ((["prov", "fe_anio"], "prov + anio"), (["prov", "reg_anio"], "prov + region x anio")):
                tab, n, G = mco_fe(d, "l_" + c, ["zp"], fes, ["zp"])
                VT.append([vlab, RES_Y[c], elab, flab] + tab.iloc[0, 1:].tolist() + [n])
        g10 = d[d.prov.isin(TRAT + CTRL)].reset_index(drop=True)
        post = g10.post.values

        def did(trat):
            t = g10.prov.isin(trat).values.astype(float)
            Mx = demean(np.column_stack([g10["l_" + c].values, t * post]), [g10.prov.values, g10.anio.values])
            return np.linalg.lstsq(Mx[:, 1:], Mx[:, 0], rcond=None)[0][0]
        b = did(TRAT)
        dist = np.array([did(list(s)) for s in itertools.combinations(TRAT + CTRL, 5)])
        V5.append([vlab, RES_Y[c], b, (np.abs(dist) >= abs(b) - 1e-12).mean()])
VT = pd.DataFrame(VT, columns=["salto", "resultado", "exposicion", "efectos_fijos", "coef_por_1DE",
                               "ee_cluster_prov", "p_cluster", "p_wild", "N"])
V5 = pd.DataFrame(V5, columns=["salto", "resultado", "dif_en_dif_pobres_vs_ricas_log", "p_aleatorizacion"])
print("\nVentanas: exposicion continua (coeficiente por 1 desvio estandar, en log)")
print(VT.round(4).to_string(index=False))
print("\nVentanas: 5 pobres vs 5 ricas (log)")
print(V5.round(4).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from comun import FIG
fig, ax = plt.subplots(figsize=(8, 4.2))
for c, col in (("dep_bess", "#2a6fb0"), ("dep_oede", "#7a9cc6"), ("mono_recaud", "#c0632b")):
    s = BR[BR.resultado == RES_Y[c]]
    ax.plot(s.anio, 100 * s.brecha_pobres_menos_ricas_log, marker="o", ms=3.5, lw=2, color=col, label=RES_Y[c])
for x, t in ((2009.85, "AUH"), (2019.95, "Tarjeta Alimentar"), (2024.2, "Duplic.")):
    ax.axvline(x, color="#999999", lw=1, ls="--")
    ax.text(x + 0.15, -7.5, t, fontsize=8, color="#555555", va="bottom")
ax.axhline(0, color="#333333", lw=0.8)
ax.set_ylabel("Brecha pobres - ricas (%, ref. 2008; monotributo ref. 2019)")
ax.set_title("Registro privado por habitante: 5 provincias pobres vs 5 ricas", fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(-8, 27)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(FIG, "fig11_sustitucion_serie_larga.png"))

guardar({"event_study": ES, "brecha_pobres_ricas": BR, "ventanas_continua": VT, "ventanas_5v5": V5,
         "panel": D.drop(columns=["z"] + [c for c in D.columns if c.startswith("z_")], errors="ignore")},
        "16_sustitucion_serie_larga")
print("\nListo")
