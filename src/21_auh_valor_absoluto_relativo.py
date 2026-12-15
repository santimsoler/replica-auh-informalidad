# -*- coding: utf-8 -*-
"""Valor de la AUH y formalizacion de los padres pobres, con la muestra y la especificacion de Garganta y
Gasparini (pondera, cluster panel x region, controles del do-file) y la definicion de formalidad elegida
(FORMALIDAD=calib), con control de crecimiento del producto provincial.

Series mensuales (promedio de los 12 meses entre las dos observaciones del panel):
  valor absoluto (capacidad de compra): AUH por hijo en dolares internacionales constantes de 2021,
     AUH_t / (PPA_consumo_2021 x IPC_t / IPC_2021): la PPA del consumo privado de 2021 (Banco Mundial,
     PA.NUS.PRVT.PP, 42,99 pesos por dolar internacional; ultimo anio de referencia del ICP) fija el nivel y el IPC
     empalmado (INDEC; San Luis 2007-2015) lo lleva a cada mes. Robustez: PPA anual del PIB del Banco Mundial
     (PA.NUS.PPP) en cada anio, en dolares de 2021 con el IPC de EE.UU. (para 2007-2015 el Banco Mundial
     extrapola con los indices oficiales de esos anios).
  valor relativo: (AUH + Tarjeta Alimentar de una familia con un hijo) / asignacion por hijo del SUAF del
     primer tramo. Hasta dic-2023 el SUAF del primer tramo es igual a la AUH (sin Tarjeta, el cociente vale 1);
     desde la duplicacion de ene-2024 es la mitad.
Estimaciones (MCO ponderado con PONDERA, errores por panel x region):
  A. brecha con hijos - sin hijos de cada panel (controles de G&G) junto a las dos series;
  B. y = EF panel + b*con_hijos + c*con_hijos x valor + controles de G&G + crecimiento:
       absoluto, paneles 2009-2025 y 2005-2025 (AUH = 0 antes de nov-2009); c en pp por cada 100 dolares PPA;
       relativo, paneles 2019-2025 sin pandemia (y robustez 2016-2025); c en pp por cada 0,1 del cociente.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import paneles_gg, BASE_GG, mco, guardar, DATA, FIG, DEFINICION

# ---------------------------------------------------------------- series mensuales
auh = pd.read_csv(os.path.join(DATA, "auh", "monto_auh_mensual.csv"), parse_dates=["indice_tiempo"]).set_index(
    "indice_tiempo").auh
meses = pd.date_range("2004-01-01", "2026-12-01", freq="MS")
auh = auh.reindex(meses).fillna(0)
ta = pd.read_csv(os.path.join(DATA, "auh", "tarjeta_alimentar_1hijo.csv"))
ta = pd.Series(ta.monto_1hijo.values, index=pd.to_datetime(ta.desde)).reindex(meses, method="ffill").fillna(0)
suaf1 = auh.where(meses < "2024-01-01", auh / 2)
rel = ((auh + ta) / suaf1).where(auh > 0)

ipc = pd.read_csv(os.path.join(DATA, "precios", "ar_inflacion_mensual_2003_2026.csv"))
ipc = pd.Series(ipc.indice_base_nov2003_100.values, index=pd.to_datetime(ipc.periodo)).reindex(meses).ffill()
f_ppa = os.path.join(DATA, "ppa", "ppa_anual.csv")
auh_ppa = auh_ppa_bm = None
if os.path.exists(f_ppa):
    P = pd.read_csv(f_ppa).set_index("anio")
    ipc_anual = ipc.groupby(ipc.index.year).mean()
    # principal: nivel anclado en la PPA del consumo privado de 2021 (ultimo anio de referencia del ICP) y
    # llevado a cada mes con el IPC empalmado: dolares internacionales constantes de 2021
    auh_ppa = auh / (P.ppa_consumo[2021] * ipc / ipc_anual[2021])
    # robustez: PPA anual del PIB del Banco Mundial en cada anio (mensualizada con el IPC argentino), en dolares de
    # 2021 con el IPC de EE.UU.; 2026 se extiende con inflacion relativa (EE.UU. +2,7% anual desde 2024)
    usa = P.ipc_usa.copy()
    for a_ in (2025, 2026):
        usa[a_] = usa[a_ - 1] * 1.027
    pp = P.ppa_pbi.copy()
    pp[2026] = pp[2025] * (ipc_anual[2026] / ipc_anual[2025]) / (usa[2026] / usa[2025])
    ppa_m = pd.Series([pp[m.year] * ipc[m] / ipc_anual[m.year] for m in meses], index=meses)
    usa_m = pd.Series([usa[m.year] / usa[2021] for m in meses], index=meses)
    auh_ppa_bm = auh / ppa_m / usa_m
else:
    print("Sin data/ppa/ppa_anual.csv: se omite el valor absoluto en PPA")
SER = pd.DataFrame({"auh": auh, "tarjeta_1hijo": ta, "suaf_tramo1": suaf1, "relativo": rel,
                    "auh_ppa_2021": auh_ppa if auh_ppa is not None else np.nan,
                    "auh_ppa_bm_2021": auh_ppa_bm if auh_ppa_bm is not None else np.nan})


def promedio_panel(s, y, q):
    ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
    v = s[(s.index >= ini) & (s.index < ini + pd.DateOffset(months=12))]
    return v.mean()


# ---------------------------------------------------------------- paneles
D = paneles_gg()
D["relativo"] = [promedio_panel(rel.fillna(0), a, q) for a, q in zip(D.anio, D.q)]
D["treat_x_rel10"] = D.treat * 10 * D.relativo
if auh_ppa is not None:
    D["auh_ppa"] = [promedio_panel(auh_ppa, a, q) for a, q in zip(D.anio, D.q)]
    D["treat_x_ppa100"] = D.treat * D.auh_ppa / 100
    D["auh_ppa_bm"] = [promedio_panel(auh_ppa_bm, a, q) for a, q in zip(D.anio, D.q)]
    D["treat_x_ppabm100"] = D.treat * D.auh_ppa_bm / 100
CREC = ["crec_pbg", "treat_x_crec"]
for a in sorted(D.anio.unique())[1:]:
    D["p_%d" % a] = (D.anio == a).astype(int)
print("Definicion:", DEFINICION, "| N:", len(D))

# ---------------------------------------------------------------- A. brecha por panel
BR = []
for a, d in D.groupby("anio"):
    fila = [a, d.relativo.mean(), d.auh_ppa.mean() if "auh_ppa" in d else np.nan, len(d)]
    for yv in ("y", "y_asal", "y_cp"):
        r, _, _ = mco(d, ["treat"] + BASE_GG, [], y=yv, peso="PONDERA")
        fila += [100 * r["treat"][0], 100 * r["treat"][1]]
    BR.append(fila)
BR = pd.DataFrame(BR, columns=["anio_inicio", "auh_relativa", "auh_ppa_2021", "N", "brecha_total_pp", "ee_total",
                               "brecha_asal_pp", "ee_asal", "brecha_cp_pp", "ee_cp"])
pd.set_option("display.width", 220)
print("\nA. Brecha con hijos - sin hijos por panel (ponderada, controles de G&G)\n", BR.round(3).to_string(index=False))


# ---------------------------------------------------------------- B. interacciones
def interaccion(M, var, etiqueta, unidad):
    pan = ["p_%d" % a for a in sorted(M.anio.unique())[1:]]
    out = []
    for control, extra in (("sin control", []), ("control crecimiento PBG", CREC)):
        for yv in ("y", "y_asal", "y_cp"):
            r, _, _ = mco(M, [var, "treat"] + BASE_GG + pan + extra, [], y=yv, grupo="clu0", peso="PONDERA")
            b, se, p = r[var]
            out.append([etiqueta, unidad, control, yv, 100 * b, 100 * se, p, len(M), M.anio.nunique()])
    return out


filas = []
filas += interaccion(D[D.anio >= 2019], "treat_x_rel10", "relativo AUH+Tarjeta / SUAF, paneles 2019-2025",
                     "pp por 0,1 del cociente")
filas += interaccion(D[D.anio >= 2016], "treat_x_rel10", "relativo AUH+Tarjeta / SUAF, paneles 2016-2025",
                     "pp por 0,1 del cociente")
if auh_ppa is not None:
    filas += interaccion(D[D.anio >= 2009], "treat_x_ppa100", "AUH en dolares PPA 2021, paneles 2009-2025",
                         "pp por 100 USD PPA")
    filas += interaccion(D, "treat_x_ppa100", "AUH en dolares PPA 2021, paneles 2005-2025", "pp por 100 USD PPA")
    filas += interaccion(D[D.anio >= 2009], "treat_x_ppabm100", "robustez: PPA anual BM, paneles 2009-2025",
                         "pp por 100 USD PPA")
IT = pd.DataFrame(filas, columns=["serie", "unidad", "control", "resultado", "coef_pp", "ee", "p", "N", "paneles"])
print("\nB. Con hijos x valor de la AUH (MCO ponderado, cluster panel x region)\n", IT.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex="col", gridspec_kw={"height_ratios": [1, 1.3]})
for j, (serie, col, lab, desde) in enumerate((("auh_ppa_2021", "#2a6fb0", "AUH por hijo (USD PPA 2021)", 2004),
                                               ("auh_relativa", "#7a3fa0", "(AUH + Tarjeta) / SUAF 1er tramo", 2016))):
    b = BR[BR.anio_inicio >= desde]
    axs[0, j].plot(b.anio_inicio, b[serie], color=col, marker="o", ms=3.5, lw=2)
    axs[0, j].set_title(lab + " (promedio del panel)", fontsize=10, loc="left")
    axs[1, j].bar(b.anio_inicio, b.brecha_total_pp, color="#8a9bb0", width=0.7)
    axs[1, j].errorbar(b.anio_inicio, b.brecha_total_pp, yerr=1.96 * b.ee_total, fmt="none", ecolor="#333333", lw=0.8)
    axs[1, j].axhline(0, color="#333333", lw=0.8)
    axs[1, j].set_title("brecha de formalizacion con hijos - sin hijos (pp)", fontsize=10, loc="left")
    for ax in axs[:, j]:
        ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Brecha de formalizacion por panel y valor de la AUH - definicion: %s" % DEFINICION, fontsize=11, x=0.01,
             ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig14_auh_valor_brecha%s.png" % comun.SUFIJO))

guardar({"interacciones": IT, "brecha_por_panel": BR, "series_mensuales": SER.reset_index().rename(
    columns={"index": "mes"})}, "21_auh_valor_absoluto_relativo")
print("\nListo")
