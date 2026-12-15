# -*- coding: utf-8 -*-
"""Hipotesis de filtracion: la ANSES no cruzaba bien los datos de los asalariados registrados de la construccion
y no les daba de baja la AUH.

Si fuera asi, un trabajador de la construccion con hijos podia registrarse sin perder la AUH: no tendria el
desincentivo a formalizarse, lo que explicaria que la construccion no muestre el efecto negativo de 2009.

Implicacion observable (EPH): despues de nov-2009, los hogares POBRES CON HIJOS cuyo asalariado registrado
principal (PP07H == 1) trabaja en la construccion deberian declarar ingresos por subsidio o ayuda social (V5_M > 0,
en cualquier miembro: la AUH la suele cobrar la madre) con mas frecuencia que los hogares equivalentes cuyo
registrado trabaja en otra rama privada. La AUH es incompatible con el empleo registrado del padre o la madre,
asi que en esos hogares no deberia aparecer (salvo servicio domestico, que se excluye).

Disenio:
  - Hogares con al menos un asalariado registrado de 18-70 anios que es jefe o conyuge (la incompatibilidad es
    con el empleo registrado de los padres), con hijos del jefe menores de 18, sin ningun miembro en servicio domestico ni
    cuentapropista/patron; rama del registrado de mayor ingreso; sector privado (PP04A == 2). Aparte se muestra
    el sector publico (los empleados de las cajas provinciales no transferidas no estaban en el SIPA).
  - Hogares de la mitad inferior del ingreso per capita familiar (DECCFR 1-5).
  - Resultado: algun miembro declara V5_M > 0.
  - Brecha construccion - resto de ramas privadas, por anio; diferencia en diferencias 2004-2008 contra
    2010-2015 (y contra 2016-2019, 2022-2025), y triple diferencia con los hogares sin hijos (placebo: no
    pueden cobrar AUH). PONDERA, errores por aglomerado.
Advertencia: V5 tambien capta otros programas (Plan Jefes antes de 2009, Argentina Trabaja, Potenciar). Los
hogares sin hijos sirven para descontar lo que no es AUH.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import cargar_eph, existe_eph, mco, guardar, FIG, series_auh

AUH = series_auh()
filas = []
for y in range(2004, 2026):
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        d["hog"] = d.CODUSU.astype(str) + "_" + d.NRO_HOGAR.astype(str)
        d["v5m"] = pd.to_numeric(d.V5_M, errors="coerce").clip(lower=0).fillna(0)
        d["v5"] = (d.v5m > 0).astype(int)
        d["men18"] = ((d.CH06 < 18) & (d.CH03 == 3)).astype(int)
        # la incompatibilidad de la AUH es con el empleo registrado del padre o la madre: jefe o conyuge
        d["reg"] = ((d.ESTADO == 1) & (d.CAT_OCUP == 3) & (d.PP07H == 1) & d.CH06.between(18, 70) & d.CH03.isin([1, 2])
                    & (d.rama != "servicio domestico")).astype(int)
        d["excl"] = ((d.ESTADO == 1) & ((d.rama == "servicio domestico") | d.CAT_OCUP.isin([1, 2]))).astype(int)
        H = d.groupby("hog").agg(v5=("v5", "max"), v5m=("v5m", "sum"), hijos=("men18", "sum"), nreg=("reg", "sum"), excl=("excl", "max"),
                                 DECCFR=("DECCFR", "first"), PONDERA=("PONDERA", "first"),
                                 AGLOMERADO=("AGLOMERADO", "first"), REGION=("REGION", "first"))
        R = d[d.reg == 1].sort_values("P21", ascending=False).drop_duplicates("hog").set_index("hog")
        H = H.join(R[["rama", "PP04A"]], how="inner")
        H = H[(H.excl == 0) & H.DECCFR.between(1, 5)]
        H["anio"], H["q"] = y, q
        ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
        m = AUH[(AUH.index >= ini) & (AUH.index < ini + pd.DateOffset(months=3))]
        H["auh_mes"], H["tarjeta_mes"] = m.auh.mean(), m.tarjeta.mean()
        filas.append(H.reset_index())
    for k in [k for k in comun._cache if k[0] <= y]:
        del comun._cache[k]
B = pd.concat(filas, ignore_index=True)
B["con_hijos"] = (B.hijos > 0).astype(int)
# monto compatible con la AUH: entre el 60% (cobro del 80% mensual, redondeos) y el 130% de AUH x hijos (hasta 5),
# sumando la Tarjeta Alimentar desde 2020 como tope superior alternativo
k = B.hijos.clip(upper=5)
lo = 0.6 * B.auh_mes * k
hi = 1.3 * (B.auh_mes * k + B.tarjeta_mes)
B["v5_auh"] = ((B.v5m >= lo) & (B.v5m <= hi) & (B.auh_mes > 0) & (B.hijos > 0)).astype(int)
B["sector"] = np.where(B.PP04A == 1, "publico", "privado")
B["constr"] = ((B.rama == "construccion") & (B.sector == "privado")).astype(int)
B["grupo"] = np.where(B.sector == "publico", "publico", np.where(B.constr == 1, "construccion", "privado resto"))
print("Hogares:", len(B), B.groupby(["grupo", "con_hijos"]).size().unstack().to_string())

# ---------------------------------------------------------------- tasas por anio
T = (B.groupby(["anio", "con_hijos", "grupo"]).apply(lambda g: 100 * np.average(g.v5, weights=g.PONDERA))
     .unstack("grupo"))
TA = (B[B.con_hijos == 1].groupby(["anio", "grupo"]).apply(lambda g: 100 * np.average(g.v5_auh, weights=g.PONDERA))
      .unstack("grupo"))
TA["brecha_constr"] = TA["construccion"] - TA["privado resto"]
T["brecha_constr"] = T["construccion"] - T["privado resto"]
T["brecha_publico"] = T["publico"] - T["privado resto"]
pd.set_option("display.width", 220)
print("\n% de hogares con V5 > 0 (pobres, con asalariado registrado)\n", T.round(1).unstack("con_hijos").to_string())

print("\n% de hogares con hijos con un monto de V5 compatible con la AUH\n", TA.loc[2009:].round(1).to_string())
pre_auh = B[(B.anio.between(2010, 2025)) & (B.con_hijos == 1)]
print("\nPromedio 2010-2025 (con hijos): V5>0 y monto compatible con AUH, por grupo\n",
      pre_auh.groupby("grupo").apply(lambda g: pd.Series({"v5": 100 * np.average(g.v5, weights=g.PONDERA),
                                                         "v5_auh": 100 * np.average(g.v5_auh, weights=g.PONDERA),
                                                         "N": len(g)})).round(1).to_string())

# brecha agrupada 2010-2025 en el monto compatible con la AUH (con hijos), con efectos de anio
w = pre_auh[pre_auh.grupo.isin(["construccion", "privado resto"])].copy()
w["y"] = 100 * w.v5_auh
for a in sorted(w.anio.unique())[1:]:
    w["a_%d" % a] = (w.anio == a).astype(int)
r, _, _ = mco(w, ["constr"] + [c for c in w.columns if c.startswith("a_")], [], y="y", grupo="AGLOMERADO", peso="PONDERA")
print("\nBrecha construccion - resto privado en monto compatible con AUH, 2010-2025: %.2f pp (ee %.2f, p %.3f)"
      % (r["constr"][0], r["constr"][1], r["constr"][2]))
w["y"] = 100 * w.v5
r, _, _ = mco(w, ["constr"] + [c for c in w.columns if c.startswith("a_")], [], y="y", grupo="AGLOMERADO", peso="PONDERA")
print("Brecha construccion - resto privado en V5 > 0, 2010-2025: %.2f pp (ee %.2f, p %.3f)"
      % (r["constr"][0], r["constr"][1], r["constr"][2]))

# ---------------------------------------------------------------- diferencias en diferencias
PERIODOS = {"2010-2015": range(2010, 2016), "2016-2019": range(2016, 2020), "2022-2025": range(2022, 2026)}
PRE = range(2004, 2009)
DD = []
for comp in ("construccion", "publico"):
    P = B[B.grupo.isin([comp, "privado resto"])].copy()
    P["g"] = (P.grupo == comp).astype(int)
    for nom, per in PERIODOS.items():
        w = P[P.anio.isin(list(PRE) + list(per))].copy()
        w["post"] = w.anio.isin(per).astype(int)
        w["g_x_post"] = w.g * w.post
        w["y"] = 100 * w.v5
        for a in sorted(w.anio.unique())[1:]:
            w["a_%d" % a] = (w.anio == a).astype(int)
        fe = [c for c in w.columns if c.startswith("a_")]
        out = [comp, nom]
        for h in (1, 0):
            r, _, _ = mco(w[w.con_hijos == h], ["g", "g_x_post"] + fe, [], y="y", grupo="AGLOMERADO", peso="PONDERA")
            out += [r["g_x_post"][0], r["g_x_post"][2]]
        w["h"] = w.con_hijos
        for c in ("g_x_post", "g"):
            w["%s_x_h" % c] = w[c] * w.h
        for f in fe:
            w[f + "_h"] = w[f] * w.h
        r, _, _ = mco(w, ["g", "h", "g_x_h", "g_x_post", "g_x_post_x_h"] + fe + [f + "_h" for f in fe], [], y="y",
                      grupo="AGLOMERADO", peso="PONDERA")
        DD.append(out + [r["g_x_post_x_h"][0], r["g_x_post_x_h"][2], len(w)])
DD = pd.DataFrame(DD, columns=["comparacion", "post", "did_con_hijos_pp", "p_con_hijos", "did_sin_hijos_pp",
                               "p_sin_hijos", "triple_pp", "p_triple", "N"])
print("\nDiferencia en diferencias contra el resto de las ramas privadas (pre 2004-2008), en pp de hogares con V5\n",
      DD.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, h, tit in ((axs[0], 1, "hogares con hijos"), (axs[1], 0, "hogares sin hijos (placebo)")):
    t = T.xs(h, level="con_hijos")
    for c, col in (("construccion", "#c0632b"), ("privado resto", "#5b8fc7"), ("publico", "#8a8a8a")):
        ax.plot(t.index, t[c], color=col, lw=1.8, marker="o", ms=3.5, label=c)
    ax.axvline(2009.85, color="#999999", lw=1, ls="--")
    ax.set_title(tit, fontsize=10, loc="left")
    ax.set_xticks(range(2004, 2026, 3))
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("% con ingreso por subsidio o ayuda social")
axs[0].legend(frameon=False, fontsize=8, title="rama del asalariado registrado", title_fontsize=8)
fig.suptitle("Hogares de la mitad inferior con un asalariado registrado: declaran subsidio o ayuda social",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig21_filtracion_construccion%s.png" % comun.SUFIJO))

guardar({"tasas": T.reset_index(), "monto_auh": TA.reset_index(), "did": DD}, "27_filtracion_construccion")
print("\nListo")
