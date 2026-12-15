# -*- coding: utf-8 -*-
"""Garganta y Gasparini en ventana movil, 2004-2025, con la definicion de formalidad elegida (por defecto la
calibrada con monotributistas: FORMALIDAD=calib).

Para cada anio Y se estima exactamente la especificacion (2) de G&G:
    y = a + b1*con_hijos + b2*post + beta*con_hijos x post + controles + EF de educacion, region y panel
con los paneles anuales del primer semestre (t -> t+1) que empiezan en Y-4 ... Y-1 (pre) y en Y, Y+1 (post).
G&G es el caso Y = 2009. MCO, errores agrupados por hogar. beta se descompone en sus dos canales:
  asalariado registrado en t+1 (descuento jubilatorio) y cuentapropista formal en t+1 (monotributista).
Ademas, la brecha con hijos - sin hijos de cada panel (con controles). Sin ponderar (como G&G) y con PONDERA.
El panel 2015 -> 2016 no existe: INDEC cambio el codigo de vivienda (CODUSU) en 2016 y la base 2015 no trae
fecha de nacimiento para emparejar por composicion del hogar. El decreto 593/2016 se mide con la ventana
Y = 2016 (flujos 2012-2014 contra 2016-2017).

Cambios de incentivos para los padres con hijos (fecha y panel que la cruza):
  nov-2009  AUH: informales y monotributistas sociales la cobran; el monotributista comun no cobra nada.
  may-2016  Decreto 593/2016: los monotributistas pasan a cobrar asignaciones familiares (formalizarse como
            monotributista deja de costar la AUH).
  dic-2019  Tarjeta Alimentar (solo AUH; hijos hasta 6 anios); may-2021 ampliacion hasta 14 anios.
  ene-2024  duplicacion de la AUH; la asignacion familiar del SUAF (asalariados y monotributistas) no se
            duplica: desde ahi la AUH vale casi el doble que la asignacion del primer tramo.
Se excluyen los paneles que tocan la pandemia y las politicas de emergencia: T2 2019 -> T2 2020 y todos los que
empiezan en 2020 y 2021 (IFE, refuerzos, ampliacion de la Tarjeta y del Potenciar Trabajo). La ventana pre son
los 4 paneles disponibles mas recientes antes de Y.

Control por crecimiento: variacion logaritmica del VAB provincial entre t y t+1 (CEPAL, 2004-2024; 2025 y 2026
con el crecimiento nacional del INDEC: +4,4% en 2025 y +2,2% en el primer semestre de 2026) y su interaccion
con el grupo tratado (el ciclo puede afectar distinto a padres y no padres de bajos ingresos).

Tabla de eventos: para cada cambio de incentivos, dos versiones de "post": (a) como G&G, con el panel que cruza
la fecha (t antes, t+1 despues) y el siguiente; (b) solo paneles enteramente posteriores (t despues de la
fecha), dejando afuera el de transicion. Cada una con y sin control de crecimiento, sin ponderar y con PONDERA.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import panel_eph, existe_eph, mco, guardar, DEFINICION, FIG

CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids"]
FE = ["NIVEL_ED", "REGION", "anio"]
PANDEMIA = {(2019, 2)} | {(a, q) for a in (2020, 2021) for q in (1, 2)}
EVENTOS = {2009: "AUH (nov-2009)", 2016: "AF monotributistas (may-2016)", 2019: "Tarjeta Alimentar (dic-2019)",
           2023: "Duplicacion AUH sin SUAF (ene-2024)"}
# eventos: (paneles post que cruzan la fecha + siguiente, paneles enteramente posteriores, paneles pre)
EV = {"AUH (nov-2009)": ([2009, 2010], [2010, 2011], [2005, 2006, 2007, 2008]),
      "AF monotributistas (may-2016)": ([2016, 2017], [2016, 2017], [2011, 2012, 2013, 2014]),
      "Tarjeta Alimentar (dic-2019)": ([2019], [2022], [2016, 2017, 2018]),
      "Duplicacion AUH sin SUAF (ene-2024)": ([2023, 2024], [2024, 2025], [2017, 2018, 2019, 2022])}

# ---------------------------------------------------------------- paneles del primer semestre
frames = []
for y in range(2004, 2026):
    for q in (1, 2):
        if (y, q) in PANDEMIA or not (existe_eph(y, q) and existe_eph(y + 1, q)):
            continue
        d = panel_eph(y, q)
        d["y_asal"] = ((d.CAT_OCUP_1 == 3) & (d.formal_1 == 1)).astype(int)
        d["y_cp"] = ((d.CAT_OCUP_1 == 2) & (d.formal_1 == 1)).astype(int)
        frames.append(d)
    for k in [k for k in comun._cache if k[0] < y]:          # libera memoria
        del comun._cache[k]
D = pd.concat(frames, ignore_index=True).sort_values(["anio", "q"])
D = D.drop_duplicates(["pid", "anio"], keep="first").reset_index(drop=True)
V = comun.vab_cepal().groupby(["prov", "anio"]).vab.sum().unstack()
V[2025] = V[2024] * 1.044                     # INDEC: PIB 2025 +4,4%
V[2026] = V[2025] * 1.022                     # INDEC: primer semestre 2026 +2,2% interanual
G = np.log(V).diff(axis=1)                    # crecimiento entre t-1 y t
D["crec_pbg"] = [100 * G.loc[p, a + 1] if p in G.index else np.nan for p, a in zip(D.prov, D.anio)]
D["treat_x_crec"] = D.treat * D.crec_pbg
CREC = ["crec_pbg", "treat_x_crec"]
print("Definicion:", DEFINICION, "| paneles (anio de inicio):", sorted(D.anio.unique()), "| N:", len(D))

# ---------------------------------------------------------------- brecha por panel
BR = []
for a, d in D.groupby("anio"):
    fila = [a, len(d), 100 * d[d.treat == 1].y.mean(), 100 * d[d.treat == 0].y.mean()]
    for yv in ("y", "y_asal", "y_cp"):
        r, _, _ = mco(d, ["treat"] + CTRL, ["NIVEL_ED", "REGION"], y=yv)
        fila += [100 * r["treat"][0], 100 * r["treat"][1]]
    BR.append(fila)
BR = pd.DataFrame(BR, columns=["anio_inicio", "N", "tasa_con_hijos", "tasa_sin_hijos", "brecha_total_pp", "ee_total",
                               "brecha_asalariado_pp", "ee_asal", "brecha_cuentaprop_pp", "ee_cp"])
pd.set_option("display.width", 230)
print("\nBrecha con hijos - sin hijos por panel (pp, con controles)\n", BR.round(2).to_string(index=False))

# ---------------------------------------------------------------- DiD de G&G en ventana movil
VM = []
anios = sorted(D.anio.unique())
for Y in anios:
    pre = [a for a in anios if a < Y][-4:]
    post = [a for a in anios if Y <= a <= Y + 1]
    if len(pre) < 3 or len(post) < 1:
        continue
    w = D[D.anio.isin(pre + post)].copy()
    w["post"] = w.anio.isin(post).astype(int)
    w["treat_x_post"] = w.treat * w.post
    fila = [Y, "%d-%d" % (min(pre), max(pre)), "%d-%d" % (min(post), max(post)), EVENTOS.get(Y, "")]
    for peso in (None, "PONDERA"):
        for yv in ("y", "y_asal", "y_cp"):
            r, _, _ = mco(w, ["treat", "post", "treat_x_post"] + CTRL + CREC, FE, y=yv, peso=peso)
            b, se, p = r["treat_x_post"]
            fila += [100 * b, 100 * se, p]
    VM.append(fila + [len(w)])
VM = pd.DataFrame(VM, columns=["Y", "paneles_pre", "paneles_post", "evento", "did_total_pp", "ee_total", "p_total",
                               "did_asalariado_pp", "ee_asal", "p_asal", "did_cuentaprop_pp", "ee_cp", "p_cp",
                               "did_total_pond", "ee_total_pond", "p_total_pond", "did_asal_pond", "ee_asal_pond",
                               "p_asal_pond", "did_cp_pond", "ee_cp_pond", "p_cp_pond", "N"])
print("\nDiD de Garganta y Gasparini en ventana movil (pp; pre = 4 paneles previos, post = Y y Y+1; con control"
      " de crecimiento)\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- tabla de eventos
EVT = []
for ev, (cruza, despues, pre) in EV.items():
    for version, post in (("a. con panel que cruza (G&G)", cruza), ("b. solo paneles posteriores", despues)):
        w = D[D.anio.isin(pre + post)].copy()
        w["post"] = w.anio.isin(post).astype(int)
        w["treat_x_post"] = w.treat * w.post
        for control, extra in (("sin control", []), ("control crecimiento PBG", CREC)):
            for peso in (None, "PONDERA"):
                fila = [ev, version, control, "PONDERA" if peso else "sin ponderar", ",".join(map(str, pre)),
                        ",".join(map(str, post))]
                for yv in ("y", "y_asal", "y_cp"):
                    r, _, _ = mco(w, ["treat", "post", "treat_x_post"] + CTRL + extra, FE, y=yv, peso=peso)
                    b, se, p = r["treat_x_post"]
                    fila += [100 * b, 100 * se, p]
                EVT.append(fila + [len(w)])
EVT = pd.DataFrame(EVT, columns=["evento", "version", "control", "ponderacion", "paneles_pre", "paneles_post",
                                 "did_total_pp", "ee_total", "p_total", "did_asalariado_pp", "ee_asal", "p_asal",
                                 "did_cuentaprop_pp", "ee_cp", "p_cp", "N"])
print("\nEventos (pp)\n", EVT.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4.6))
for c, col, lab in (("did_total_pp", "#1f3b5c", "total"), ("did_asalariado_pp", "#5b8fc7", "asalariado registrado"),
                    ("did_cuentaprop_pp", "#c0632b", "cuentapropista monotributista")):
    ax.plot(VM.Y, VM[c], marker="o", ms=3.5, lw=2 if c == "did_total_pp" else 1.5, color=col, label=lab)
ax.plot(VM.Y, VM.did_total_pond, ls="--", lw=1.5, color="#1f3b5c", label="total, ponderado (PONDERA)")
e = VM.ee_total
ax.fill_between(VM.Y, VM.did_total_pp - 1.96 * e, VM.did_total_pp + 1.96 * e, color="#1f3b5c", alpha=0.12, lw=0)
for x, t in EVENTOS.items():
    t = t.split(" (")[0] + " (" + t.split(" (")[1] if "(" in t else t
    ax.axvline(x, color="#999999", lw=1, ls="--")
    ax.text(x + 0.12, -7.6, t.split(" (")[0], fontsize=7, color="#555555", rotation=90, va="bottom")
ax.set_ylim(-8, 8)
ax.axhline(0, color="#333333", lw=0.8)
ax.set_xlabel("Primer panel post: t = Y, t+1 = Y+1 (el cambio cae entre t y t+1)")
ax.set_xticks(range(2007, 2026, 2))
ax.set_ylabel("DiD con hijos x post (pp)")
ax.set_title("Garganta y Gasparini en ventana movil - definicion: %s" % DEFINICION, fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(FIG, "fig12_gg_ventana_movil%s.png" % comun.SUFIJO))

guardar({"eventos": EVT, "ventana_movil": VM, "brecha_por_panel": BR}, "17_gg_ventana_movil")
print("\nListo")
