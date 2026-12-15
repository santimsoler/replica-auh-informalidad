# -*- coding: utf-8 -*-
"""Eventos y ventana movil con la especificacion exacta de Garganta y Gasparini (do-file de los autores) y la
definicion de formalidad elegida (por defecto, la calibrada con monotributistas: FORMALIDAD=calib).

Especificacion de G&G (auh_informality.do, columna 2):
  muestra: 18-70 anios, sin educacion superior, desocupados o informales (sin patrones) en hogares sin miembros
           formales, hogar en el 30% mas pobre del ingreso per capita familiar (deciles 1-3); una observacion por
           persona y panel anual del primer semestre;
  dprobit dformal after_hij con_hijos after edad edad2 hombre pric seci secc jefe casado reg_* hog_hijos t_*
           [pw=pondera], vce(cluster panel x region)
  efecto: cambio discreto de after_hij evaluado en las medias ponderadas. Se reporta tambien MCO ponderado.
Agregado: control de crecimiento del producto provincial entre t y t+1 (VAB CEPAL; 2025-2026 con el PIB
nacional) y su interaccion con el grupo tratado. Se excluyen los paneles que empiezan en 2020 y 2021.

1. Eventos (mismos momentos que el script 17): AUH nov-2009, asignaciones familiares a monotributistas may-2016,
   Tarjeta Alimentar dic-2019, duplicacion de la AUH sin SUAF ene-2024; post (a) con el panel que cruza la
   fecha y (b) solo paneles enteramente posteriores. Resultados: formal en t+1, asalariado registrado en t+1,
   cuentapropista formal en t+1.
2. Eje en cuentapropistas (decreto 593/2016): la misma estimacion en la submuestra de cuentapropistas
   informales en t, con resultado "cuentapropista formal (monotributista) en t+1".
3. Ventana movil 2007-2025 con la especificacion exacta, para la muestra completa y la de cuentapropistas.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import panel_eph, existe_eph, mco, dprobit_gg, guardar, DEFINICION, FIG

PANDEMIA = {(2019, 2)} | {(a, q) for a in (2020, 2021) for q in (1, 2)}
EV = {"AUH (nov-2009)": ([2009, 2010], [2010, 2011], [2005, 2006, 2007, 2008]),
      "AF monotributistas (may-2016)": ([2016, 2017], [2016, 2017], [2011, 2012, 2013, 2014]),
      "Tarjeta Alimentar (dic-2019)": ([2019], [2022], [2016, 2017, 2018]),
      "Duplicacion AUH sin SUAF (ene-2024)": ([2023, 2024], [2024, 2025], [2017, 2018, 2019, 2022])}
MARCAS = {2009: "AUH", 2016: "AF monotributistas", 2019: "Tarjeta Alimentar", 2023: "Duplicacion AUH sin SUAF"}

# ---------------------------------------------------------------- paneles
frames = []
for y in range(2004, 2026):
    for q in (1, 2):
        if (y, q) in PANDEMIA or not (existe_eph(y, q) and existe_eph(y + 1, q)):
            continue
        d = panel_eph(y, q)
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
# regresores de G&G
D["pric"] = (D.NIVEL_ED == 2).astype(int)
D["seci"] = (D.NIVEL_ED == 3).astype(int)
D["secc"] = (D.NIVEL_ED == 4).astype(int)
REG = []
for r in sorted(D.REGION.unique())[1:]:
    D["reg_%d" % r] = (D.REGION == r).astype(int)
    REG.append("reg_%d" % r)
D["clu0"] = D.anio.astype(str) + "_" + D.REGION.astype(str)
BASE = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married"] + REG + ["n_kids"]
CREC = ["crec_pbg", "treat_x_crec"]
CP = D[D.CAT_OCUP == 2]                                       # cuentapropistas informales en t
print("Definicion:", DEFINICION, "| N:", len(D), "| cuentapropistas informales en t:", len(CP))


def estimar(M, pre, post, yv, extra):
    w = M[M.anio.isin(pre + post)].copy()
    w["post"] = w.anio.isin(post).astype(int)
    w["treat_x_post"] = w.treat * w.post
    tds = []
    for a in pre[1:]:                                         # dummies de panel como G&G (t2, t3, t4)
        w["t_%d" % a] = (w.anio == a).astype(int)
        tds.append("t_%d" % a)
    xs = ["treat_x_post", "treat", "post"] + BASE + tds + extra
    me, se, p, n = dprobit_gg(w, xs, yv)
    r, _, _ = mco(w, xs, [], y=yv, grupo="clu0", peso="PONDERA")
    return [100 * me, 100 * se, p, 100 * r["treat_x_post"][0], r["treat_x_post"][2], n]


# ---------------------------------------------------------------- 1 y 2. eventos
filas = []
for muestra, M, resultados in (("G&G completa", D, ("y", "y_asal", "y_cp")),
                               ("cuentapropistas informales en t", CP, ("y_cp", "y"))):
    for ev, (cruza, despues, pre) in EV.items():
        for version, post in (("a. con panel que cruza", cruza), ("b. solo paneles posteriores", despues)):
            for control, extra in (("sin control", []), ("control crecimiento PBG", CREC)):
                for yv in resultados:
                    filas.append([muestra, ev, version, control, yv] + estimar(M, pre, post, yv, extra))
EVT = pd.DataFrame(filas, columns=["muestra", "evento", "version", "control", "resultado", "dprobit_efecto_pp", "ee",
                                   "p", "mco_pond_pp", "p_mco", "N"])
pd.set_option("display.width", 230)
print("\nEventos, especificacion exacta de G&G (pp)\n", EVT.round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. ventana movil
VM = []
anios = sorted(D.anio.unique())
for muestra, M, yv in (("G&G completa", D, "y"), ("G&G completa", D, "y_asal"), ("G&G completa", D, "y_cp"),
                       ("cuentapropistas informales en t", CP, "y_cp")):
    for Y in anios:
        pre = [a for a in anios if a < Y][-4:]
        post = [a for a in anios if Y <= a <= Y + 1]
        if len(pre) < 3:
            continue
        VM.append([muestra, yv, Y, "%d-%d" % (min(pre), max(pre)), "%d-%d" % (min(post), max(post)),
                   MARCAS.get(Y, "")] + estimar(M, pre, post, yv, CREC))
VM = pd.DataFrame(VM, columns=["muestra", "resultado", "Y", "paneles_pre", "paneles_post", "evento",
                               "dprobit_efecto_pp", "ee", "p", "mco_pond_pp", "p_mco", "N"])
print("\nVentana movil, especificacion exacta de G&G con control de crecimiento (pp)\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (muestra, series) in zip(axs, (("G&G completa", (("y", "total", "#1f3b5c"), ("y_asal", "asalariado registrado", "#5b8fc7"),
                                                         ("y_cp", "cuentapropista formal", "#c0632b"))),
                                       ("cuentapropistas informales en t", (("y_cp", "cuentapropista formal", "#c0632b"),)))):
    for yv, lab, col in series:
        s = VM[(VM.muestra == muestra) & (VM.resultado == yv)]
        ax.plot(s.Y, s.dprobit_efecto_pp, marker="o", ms=3.5, lw=2 if yv == "y" else 1.5, color=col, label=lab)
        if yv == series[0][0]:
            ax.fill_between(s.Y, s.dprobit_efecto_pp - 1.96 * s.ee, s.dprobit_efecto_pp + 1.96 * s.ee, color=col,
                            alpha=0.12, lw=0)
    for x, t in MARCAS.items():
        ax.axvline(x, color="#999999", lw=1, ls="--")
        ax.text(x + 0.12, -14.5, t, fontsize=7, color="#555555", rotation=90, va="bottom")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_ylim(-15, 15)
    ax.set_xticks(range(2007, 2026, 3))
    ax.set_title(muestra, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("dprobit con hijos x post (pp)")
fig.suptitle("G&G exacto en ventana movil, con control de crecimiento - definicion: %s" % DEFINICION, fontsize=11, x=0.01,
             ha="left")
fig.savefig(os.path.join(FIG, "fig13_gg_exacto_ventana%s.png" % comun.SUFIJO))

guardar({"eventos": EVT, "ventana_movil": VM}, "20_gg_exacto_eventos")
print("\nListo")
