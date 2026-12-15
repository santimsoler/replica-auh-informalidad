# -*- coding: utf-8 -*-
"""Percepcion de la AUH en la construccion y el comercio: 2010 contra hoy.

Pregunta: hay diferencias entre la construccion y el comercio en quienes perciben el beneficio al inicio
(2010-2011)? Si las hay, perduran hoy (2024-2025)?

Unidad: hogares de la mitad inferior del ingreso per capita familiar con hijos del jefe menores de 18, cuyo
ocupado principal entre jefe y conyuge (mayor P21) trabaja en la construccion o el comercio. Categoria del
ocupado principal: asalariado registrado (PP07H == 1; la AUH es incompatible), asalariado no registrado,
cuentapropista (desde mayo de 2016 los monotributistas cobran asignaciones familiares, no AUH).
Resultados: algun miembro declara subsidio o ayuda social (V5_M > 0) y el monto es compatible con la AUH
(entre 60% y 130% de AUH x hijos, hasta 5; desde 2020 el tope suma la Tarjeta Alimentar).
Se excluyen hogares con algun miembro en servicio domestico. PONDERA, errores por aglomerado.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import cargar_eph, existe_eph, mco, guardar, FIG, series_auh

AUH = series_auh()
RAMAS2 = ("construccion", "comercio")
filas = []
for y in range(2004, 2026):
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        d["hog"] = d.CODUSU.astype(str) + "_" + d.NRO_HOGAR.astype(str)
        d["v5m"] = pd.to_numeric(d.V5_M, errors="coerce").clip(lower=0).fillna(0)
        d["hijo"] = ((d.CH06 < 18) & (d.CH03 == 3)).astype(int)
        d["dom"] = ((d.ESTADO == 1) & (d.rama == "servicio domestico")).astype(int)
        H = d.groupby("hog").agg(v5m=("v5m", "sum"), hijos=("hijo", "sum"), dom=("dom", "max"),
                                 DECCFR=("DECCFR", "first"), PONDERA=("PONDERA", "first"),
                                 AGLOMERADO=("AGLOMERADO", "first"))
        o = d[(d.ESTADO == 1) & d.CH03.isin([1, 2]) & d.CAT_OCUP.isin([2, 3])]
        o = o.sort_values("P21", ascending=False).drop_duplicates("hog").set_index("hog")
        o["cat"] = np.where(o.CAT_OCUP == 2, "cuentapropista",
                            np.where(o.PP07H == 1, "asalariado registrado", "asalariado no registrado"))
        H = H.join(o[["rama", "cat"]], how="inner")
        H = H[(H.dom == 0) & (H.hijos > 0) & H.DECCFR.between(1, 5) & H.rama.isin(RAMAS2)]
        ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
        m = AUH[(AUH.index >= ini) & (AUH.index < ini + pd.DateOffset(months=3))]
        H["auh_mes"], H["tarjeta_mes"] = m.auh.mean(), m.tarjeta.mean()
        H["anio"], H["q"] = y, q
        filas.append(H.reset_index())
    for k in [k for k in comun._cache if k[0] <= y]:
        del comun._cache[k]
B = pd.concat(filas, ignore_index=True)
k = B.hijos.clip(upper=5)
B["v5"] = (B.v5m > 0).astype(int)
B["v5_auh"] = ((B.v5m >= 0.6 * B.auh_mes * k) & (B.v5m <= 1.3 * (B.auh_mes * k + B.tarjeta_mes))
               & (B.auh_mes > 0)).astype(int)
B["constr"] = (B.rama == "construccion").astype(int)
B["periodo"] = np.select([B.anio.between(2010, 2011), B.anio.between(2024, 2025)], ["2010-2011", "2024-2025"], "")

# ---------------------------------------------------------------- tasas por periodo, rama y categoria
pd.set_option("display.width", 220)
P = B[B.periodo != ""]
TAB = (P.groupby(["cat", "periodo", "rama"])
       .apply(lambda g: pd.Series({"v5": 100 * np.average(g.v5, weights=g.PONDERA),
                                   "v5_auh": 100 * np.average(g.v5_auh, weights=g.PONDERA), "N": len(g)}))
       .unstack("rama"))
print("% de hogares pobres con hijos que perciben (construccion vs comercio)\n", TAB.round(1).to_string())

# ---------------------------------------------------------------- brechas y su cambio
BR = []
for cat in ("asalariado no registrado", "cuentapropista", "asalariado registrado", "todos"):
    w = P if cat == "todos" else P[P.cat == cat]
    w = w.copy()
    w["hoy"] = (w.periodo == "2024-2025").astype(int)
    w["constr_x_hoy"] = w.constr * w.hoy
    for a in sorted(w.anio.unique())[1:]:
        w["a_%d" % a] = (w.anio == a).astype(int)
    # controles de elegibilidad: decil de ingreso per capita familiar y cantidad de hijos
    for dc in range(2, 6):
        w["dec_%d" % dc] = (w.DECCFR == dc).astype(int)
    w["n_hijos"] = w.hijos.clip(upper=5)
    fe = [c for c in w.columns if c.startswith("a_")] + ["dec_2", "dec_3", "dec_4", "dec_5", "n_hijos"]
    if cat == "todos":
        for c in ("asalariado registrado", "cuentapropista"):
            w["c_" + c[:5]] = (w.cat == c).astype(int)
        fe += ["c_asala", "c_cuent"]
    for yv in ("v5_auh", "v5"):
        w["y"] = 100 * w[yv]
        r0, _, _ = mco(w[w.hoy == 0], ["constr"] + [f for f in fe if f in w.columns and w.loc[w.hoy == 0, f].any()],
                       [], y="y", grupo="AGLOMERADO", peso="PONDERA")
        r1, _, _ = mco(w[w.hoy == 1], ["constr"] + [f for f in fe if w.loc[w.hoy == 1, f].any()],
                       [], y="y", grupo="AGLOMERADO", peso="PONDERA")
        r, _, _ = mco(w, ["constr", "constr_x_hoy"] + fe, [], y="y", grupo="AGLOMERADO", peso="PONDERA")
        BR.append([cat, yv, r0["constr"][0], r0["constr"][2], r1["constr"][0], r1["constr"][2],
                   r["constr_x_hoy"][0], r["constr_x_hoy"][2], (w.hoy == 0).sum(), (w.hoy == 1).sum()])
BR = pd.DataFrame(BR, columns=["categoria", "resultado", "brecha_2010_11_pp", "p_2010_11", "brecha_2024_25_pp",
                               "p_2024_25", "cambio_pp", "p_cambio", "N_2010_11", "N_2024_25"])
print("\nBrecha construccion - comercio (pp), con efectos de anio, decil y cantidad de hijos\n", BR.round(3).to_string(index=False))

# ---------------------------------------------------------------- serie anual (para la figura)
S = (B[B.anio >= 2010].groupby(["anio", "cat", "rama"])
     .apply(lambda g: 100 * np.average(g.v5_auh, weights=g.PONDERA)).unstack("rama"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, cat in zip(axs, ("asalariado no registrado", "cuentapropista", "asalariado registrado")):
    s = S.xs(cat, level="cat")
    for c, col in (("construccion", "#c0632b"), ("comercio", "#5b8fc7")):
        ax.plot(s.index, s[c], color=col, lw=1.8, marker="o", ms=3.5, label=c)
    ax.set_title(cat, fontsize=10, loc="left")
    ax.set_xticks(range(2010, 2026, 3))
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("% con monto compatible con la AUH")
axs[0].legend(frameon=False, fontsize=8, title="rama del ocupado principal", title_fontsize=8)
fig.suptitle("Hogares pobres con hijos: perciben un monto compatible con la AUH", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig22_percepcion_construccion_comercio%s.png" % comun.SUFIJO))

TABp = TAB.copy()
TABp.columns = ["%s_%s" % c for c in TABp.columns]
guardar({"tasas": TABp.reset_index(), "brechas": BR, "serie": S.reset_index()}, "28_percepcion_construccion_comercio")
print("\nListo")
