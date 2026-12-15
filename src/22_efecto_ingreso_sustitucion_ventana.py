# -*- coding: utf-8 -*-
"""Dos mediciones separadas en ventana movil, con la muestra de Garganta y Gasparini, la definicion de formalidad
elegida (FORMALIDAD=calib) y controles por crecimiento del producto provincial y por la tendencia del monotributo
desde 2019 (comun.CONTROLES_GG: con hijos x crecimiento nacional de los monotributistas por habitante entre t y
t+1, solo en paneles desde 2019; antes vale 0). Si en una ventana el control no se puede separar de la variable,
la estimacion se reporta vacia.

Muestra (do-file de G&G): 18-70 anios, sin educacion superior, desocupados o informales (sin patrones) en hogares
sin miembros formales, hogar en el 30% mas pobre del ingreso per capita familiar; paneles anuales del primer
semestre (t -> t+1); se excluyen los que tocan la pandemia (empiezan en 2020 o 2021).
Estimacion en cada ventana (MCO ponderado con PONDERA, errores agrupados por panel x region, controles de G&G):
    y = EF de panel + b*con_hijos + c*(con_hijos x X) + controles de G&G + PBG (y con hijos x PBG)
        + con_hijos x crecimiento del monotributo desde 2019
X es el promedio de la serie en los 12 meses entre las dos observaciones del panel.

1. Efecto ingreso: X = poder de compra de la AUH por hijo, en dolares PPA constantes de 2021 (c en pp por cada
   100 dolares). Ventanas de 6 paneles consecutivos, 2004-2025 (antes de nov-2009 la AUH vale 0).
2. Efecto sustitucion: X = (AUH + Tarjeta Alimentar de una familia con un hijo) / asignacion por hijo del SUAF
   del primer tramo (c en pp por cada 0,1 del cociente). El cociente vale 1 hasta 2019: ventanas de 5 paneles
   consecutivos desde 2016.
Ademas, la estimacion con todos los paneles de cada serie. Resultados: formal en t+1, asalariado registrado en
t+1 y cuentapropista formal en t+1.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import paneles_gg, BASE_GG, CONTROLES_GG, colineal_con, series_auh, promedio_panel, mco, guardar, FIG, DEFINICION

S = series_auh()
D = paneles_gg()
D["ppa100"] = [promedio_panel(S.auh_ppa, a, q) / 100 for a, q in zip(D.anio, D.q)]
D["cociente10"] = [10 * promedio_panel(S.cociente, a, q) for a, q in zip(D.anio, D.q)]
D["treat_x_ppa100"] = D.treat * D.ppa100
D["treat_x_cociente10"] = D.treat * D.cociente10
CTRL_VM = "PBG + monotributo desde 2019"                      # control de las ventanas moviles
anios = sorted(D.anio.unique())
for a in anios:
    D["p_%d" % a] = (D.anio == a).astype(int)
print("Definicion:", DEFINICION, "| paneles:", anios, "| N:", len(D))


def estimar(M, var, control=CTRL_VM):
    pan = ["p_%d" % a for a in sorted(M.anio.unique())[1:]]
    extra = CONTROLES_GG[control]
    if "treat_x_mono19" in extra and colineal_con(M, var, "treat_x_mono19"):
        if (M.treat_x_mono19 != 0).any():                     # el control se confunde con la variable
            return [np.nan] * 9
        extra = [c for c in extra if c != "treat_x_mono19"]    # vale 0 en toda la ventana (antes de 2019)
    out = []
    for yv in ("y", "y_asal", "y_cp"):
        r, _, _ = mco(M, [var, "treat"] + BASE_GG + pan + extra, [], y=yv, grupo="clu0", peso="PONDERA")
        out += [100 * r[var][0], 100 * r[var][1], r[var][2]]
    return out


COLS = ["coef_total_pp", "ee_total", "p_total", "coef_asal_pp", "ee_asal", "p_asal", "coef_cp_pp", "ee_cp", "p_cp"]
MEDICIONES = {"1. efecto ingreso: AUH en USD PPA 2021 (por 100 USD)": ("treat_x_ppa100", "ppa100", 100, anios, 6),
              "2. efecto sustitucion: (AUH + Tarjeta) / SUAF (por 0,1)": ("treat_x_cociente10", "cociente10", 0.1,
                                                                           [a for a in anios if a >= 2016], 5)}
VM, TOT = [], []
for med, (var, serie, escala, pans, K) in MEDICIONES.items():
    M = D[D.anio.isin(pans)]
    for control in CONTROLES_GG:
        TOT.append([med, control, "%d-%d" % (min(pans), max(pans)), len(pans)] + estimar(M, var, control) + [len(M)])
    for i in range(len(pans) - K + 1):
        v = pans[i:i + K]
        w = D[D.anio.isin(v)]
        x = w.groupby("anio")[serie].mean() * escala
        VM.append([med, "%d-%d" % (v[0], v[-1]), v[-1], ",".join(map(str, v)), x.min(), x.max()]
                  + estimar(w, var) + [len(w)])
TOT = pd.DataFrame(TOT, columns=["medicion", "control", "paneles", "n_paneles"] + COLS + ["N"])
VM = pd.DataFrame(VM, columns=["medicion", "ventana", "ultimo_panel", "paneles", "X_min", "X_max"] + COLS + ["N"])
SERIE = D.groupby("anio").agg(auh_ppa=("ppa100", "mean"), cociente=("cociente10", "mean")).reset_index()
SERIE["auh_ppa"] *= 100
SERIE["cociente"] /= 10
pd.set_option("display.width", 230)
print("\nSerie por panel\n", SERIE.round(3).to_string(index=False))
print("\nTodos los paneles\n", TOT.round(3).to_string(index=False))
print("\nVentana movil\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 2, figsize=(11, 6.4), gridspec_kw={"height_ratios": [1, 1.5]})
for j, (med, (var, serie, escala, pans, K)) in enumerate(MEDICIONES.items()):
    s = SERIE[SERIE.anio.isin(pans)]
    col = "auh_ppa" if serie == "ppa100" else "cociente"
    axs[0, j].plot(s.anio, s[col], marker="o", ms=3.5, lw=2, color="#2a6fb0" if j == 0 else "#7a3fa0")
    axs[0, j].set_title(("AUH por hijo, USD PPA 2021" if j == 0 else "(AUH + Tarjeta) / SUAF 1er tramo")
                        + " (promedio del panel)", fontsize=10, loc="left")
    v = VM[VM.medicion == med]
    axs[1, j].plot(v.ultimo_panel, v.coef_total_pp, marker="o", ms=3.5, lw=2, color="#1f3b5c", label="total")
    axs[1, j].fill_between(v.ultimo_panel, v.coef_total_pp - 1.96 * v.ee_total, v.coef_total_pp + 1.96 * v.ee_total,
                           color="#1f3b5c", alpha=0.12, lw=0)
    axs[1, j].plot(v.ultimo_panel, v.coef_asal_pp, marker="o", ms=3, lw=1.5, color="#5b8fc7",
                   label="asalariado registrado")
    axs[1, j].plot(v.ultimo_panel, v.coef_cp_pp, marker="o", ms=3, lw=1.5, color="#c0632b",
                   label="cuentapropista formal")
    axs[1, j].axhline(0, color="#333333", lw=0.8)
    axs[1, j].set_title("con hijos x %s, ventana de %d paneles (pp)" % ("100 USD PPA" if j == 0 else "0,1 del cociente", K),
                        fontsize=10, loc="left")
    axs[1, j].set_xlabel("ultimo panel de la ventana")
    axs[1, j].set_xticks(list(v.ultimo_panel)[::2] if j == 0 else list(v.ultimo_panel))
    axs[1, j].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs[:, j]:
        ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Efecto ingreso (izq.) y efecto sustitucion (der.) - definicion: %s, muestra de G&G, control %s"
             % (DEFINICION, CTRL_VM),
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig15_ingreso_sustitucion_ventana%s.png" % comun.SUFIJO))

guardar({"todos_los_paneles": TOT, "ventana_movil": VM, "serie_por_panel": SERIE}, "22_efecto_ingreso_sustitucion_ventana")
print("\nListo")
