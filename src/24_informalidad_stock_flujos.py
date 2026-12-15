# -*- coding: utf-8 -*-
"""Como crece la informalidad de los pobres con y sin hijos: stock y flujo de formal a informal.

Definicion de formalidad: FORMALIDAD=calib (asalariado con descuento jubilatorio o cuentapropista monotributista
segun el cupo provincial). Poblacion de G&G: 18-70 anios, sin educacion superior, hogar en el 30% mas pobre del
ingreso per capita familiar (deciles 1-3), sin patrones. Con hijos = hay menores de 18 en el hogar. PONDERA,
errores agrupados por panel x region, control de crecimiento del producto provincial (y su interaccion con el
grupo con hijos). Primer semestre; sin 2020-2021.

A. Stock: entre los ocupados, tasa de informalidad (no aportantes) y sus dos partes, asalariados no registrados y
   cuentapropistas no monotributistas, con y sin hijos, por anio; brecha con hijos - sin hijos con los controles
   de G&G (en un corte de un solo anio el crecimiento del producto no corresponde: en 2024-2025 es el nacional y
   seria colineal con el grupo).
B. Flujo de formal a informal: ocupados formales en t; resultado = ocupado informal en t+1. Mismos eventos y
   muestras que el script 23 (2009 total y cuentapropistas; 2016 cuentapropistas, es decir monotributistas en t;
   2019 y 2024 total), event study con prueba de tendencias previas, diferencia en diferencias y pendientes, y
   ventana movil del total. Si la AUH empuja a salir de la formalidad, el efecto es positivo.
C. Verificaciones del script 23 (entrada a la formalidad):
   C1. 2016 como recuperacion gradual: cuentapropistas, pre 2010-2014, post 2016-2019; con hijos x anios desde
       2015 sin salto.
   C2. Tarjeta Alimentar sin el panel 2016 (pre 2013, 2014, 2017, 2018).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import (cargar_eph, existe_eph, paneles_gg, BASE_GG, mco, guardar, FIG, DEFINICION, PANDEMIA_GG, vab_cepal)

V = vab_cepal().groupby(["prov", "anio"]).vab.sum().unstack()
V[2025] = V[2024] * 1.044
V[2026] = V[2025] * 1.022
GR = np.log(V).diff(axis=1)
REG = [40, 41, 42, 43, 44]


def preparar(m, y):
    m["anio"] = y
    m["treat"] = (m.n_kids > 0).astype(int)
    m["age"] = m.CH06
    m["age2"] = m.age ** 2
    m["male"] = (m.CH04 == 1).astype(int)
    m["married"] = m.CH07.isin([1, 2]).astype(int)
    m["jefe"] = (m.CH03 == 1).astype(int)
    m["pric"] = (m.NIVEL_ED == 2).astype(int)
    m["seci"] = (m.NIVEL_ED == 3).astype(int)
    m["secc"] = (m.NIVEL_ED == 4).astype(int)
    for r in REG:
        m["reg_%d" % r] = (m.REGION == r).astype(int)
    m["clu0"] = str(y) + "_" + m.REGION.astype(str)
    m["crec_pbg"] = [100 * GR.loc[p, y + 1] if p in GR.index else np.nan for p in m.prov]
    m["treat_x_crec"] = m.treat * m.crec_pbg
    return m


# ---------------------------------------------------------------- carga: stock (A) y panel de formales (B)
ST, FL = [], []
for y in range(2004, 2026):
    for q in (1, 2):
        if (y, q) in PANDEMIA_GG or not existe_eph(y, q):
            continue
        a = cargar_eph(y, q)
        a = a[a.CH06.between(18, 70) & a.DECCFR.between(1, 3) & a.NIVEL_ED.isin([1, 2, 3, 4, 7])
              & (a.CAT_OCUP != 1)]
        oc = a[a.ESTADO == 1].copy()
        oc["informal"] = 1 - oc.formal
        oc["asal_noreg"] = ((oc.CAT_OCUP == 3) & (oc.formal == 0)).astype(int)
        oc["cp_nomono"] = ((oc.CAT_OCUP == 2) & (oc.formal == 0)).astype(int)
        oc["q"] = q
        ST.append(preparar(oc, y))
        if existe_eph(y + 1, q):
            b = cargar_eph(y + 1, q)
            f = a[(a.ESTADO == 1) & (a.formal == 1)]
            m = f.merge(b[["pid", "CH04", "CH06", "ESTADO", "formal"]], on="pid", suffixes=("", "_1"))
            m = m[(m.CH04 == m.CH04_1) & (m.CH06_1 - m.CH06).between(0, 2)].copy()
            m["y"] = ((m.ESTADO_1 == 1) & (m.formal_1 == 0)).astype(int)
            m["q"] = q
            FL.append(preparar(m, y))
    for k in [k for k in comun._cache if k[0] < y]:
        del comun._cache[k]
ST = pd.concat(ST, ignore_index=True)
FL = pd.concat(FL, ignore_index=True).sort_values(["anio", "q"]).drop_duplicates(["pid", "anio"]).reset_index(drop=True)
CREC = ["crec_pbg", "treat_x_crec"]

# ---------------------------------------------------------------- A. stock
filas = []
for (yr, t), g in ST.groupby(["anio", "treat"]):
    filas.append([yr, "con hijos" if t else "sin hijos"] + [100 * np.average(g[c], weights=g.PONDERA)
                                                           for c in ("informal", "asal_noreg", "cp_nomono")] + [len(g)])
NIV = pd.DataFrame(filas, columns=["anio", "grupo", "informalidad", "asalariado_no_registrado",
                                   "cuentapropista_no_monotributista", "N"])
BR = []
for yr, g in ST.groupby("anio"):
    fila = [yr]
    for c in ("informal", "asal_noreg", "cp_nomono"):
        r, _, _ = mco(g, ["treat"] + BASE_GG, [], y=c, grupo="hid", peso="PONDERA")   # corte de un anio: sin PBG
        fila += [100 * r["treat"][0], 100 * r["treat"][1]]
    BR.append(fila)
BR = pd.DataFrame(BR, columns=["anio", "brecha_informalidad_pp", "ee", "brecha_asal_noreg_pp", "ee_asal",
                               "brecha_cp_nomono_pp", "ee_cp"])
pd.set_option("display.width", 230)
print("A. Informalidad de los ocupados pobres (%)\n", NIV.pivot(index="anio", columns="grupo",
      values=["informalidad", "asalariado_no_registrado", "cuentapropista_no_monotributista"]).round(1).to_string())
print("\nBrecha con hijos - sin hijos (pp, con controles)\n", BR.round(2).to_string(index=False))

# ---------------------------------------------------------------- B. flujo de formal a informal
EVENTOS = {"AUH (nov-2009)": ([2004, 2005, 2006, 2007, 2008], [2009, 2010, 2011]),
           "AF monotributistas (may-2016)": ([2010, 2011, 2012, 2013, 2014], [2016, 2017, 2018]),
           "Tarjeta Alimentar (dic-2019)": ([2016, 2017, 2018], [2019, 2022]),
           "Duplicacion AUH sin SUAF (ene-2024)": ([2017, 2018, 2019, 2022], [2023, 2024, 2025])}
PRINCIPAL = {"AUH (nov-2009)": ("total", "cuentapropistas"), "AF monotributistas (may-2016)": ("cuentapropistas",),
             "Tarjeta Alimentar (dic-2019)": ("total",), "Duplicacion AUH sin SUAF (ene-2024)": ("total",)}
anios = sorted(FL.anio.unique())
for M in (FL,):
    for a_ in anios:
        M["p_%d" % a_] = (M.anio == a_).astype(int)
        M["tx_%d" % a_] = M.treat * M["p_%d" % a_]
MUESTRAS = {"total": FL, "cuentapropistas": FL[FL.CAT_OCUP == 2]}


def did_es(w, pre, post):
    ref = pre[-1]
    pans = sorted(w.anio.unique())
    fe = ["p_%d" % a_ for a_ in pans[1:]]
    inter = ["tx_%d" % a_ for a_ in pans if a_ != ref]
    r, Vc, nom = mco(w, ["treat"] + inter + BASE_GG + fe + CREC, [], y="y", grupo="clu0", peso="PONDERA")
    pv = ["tx_%d" % a_ for a_ in pre if a_ != ref]
    idx = [nom.index(v) for v in pv]
    th = np.array([r[v][0] for v in pv])
    F = th @ np.linalg.pinv(Vc[np.ix_(idx, idx)]) @ th / len(pv)
    pF = stats.f.sf(F, len(pv), w.clu0.nunique() - 1)
    es = {a_: (0.0, 0.0) if a_ == ref else r["tx_%d" % a_][:2] for a_ in pans}
    w = w.assign(post=w.anio.isin(post).astype(int))
    w["treat_x_post"] = w.treat * w.post
    w["treat_x_t"] = w.treat * (w.anio - ref)
    w["treat_x_post_x_t"] = w.treat_x_post * (w.anio - ref)
    r1, _, _ = mco(w, ["treat", "treat_x_post"] + BASE_GG + fe + CREC, [], y="y", grupo="clu0", peso="PONDERA")
    r2, _, _ = mco(w, ["treat", "treat_x_t", "treat_x_post", "treat_x_post_x_t"] + BASE_GG + fe + CREC, [], y="y",
                   grupo="clu0", peso="PONDERA")
    return es, pF, r1["treat_x_post"], r2["treat_x_t"], r2["treat_x_post"], r2["treat_x_post_x_t"]


EVF, ESF = [], []
for ev, (pre, post) in EVENTOS.items():
    for mu, M in MUESTRAS.items():
        w = M[M.anio.isin(pre + post)]
        es, pF, did, pend, salto, cambio = did_es(w, pre, post)
        EVF.append([ev, mu, "principal" if mu in PRINCIPAL[ev] else "comparacion", 100 * w[w.treat == 1].y.mean(),
                    pF, 100 * did[0], did[2], 100 * pend[0], pend[2], 100 * salto[0], salto[2], 100 * cambio[0],
                    cambio[2], len(w)])
        ESF += [[ev, mu, a_, 100 * b_, 100 * s_] for a_, (b_, s_) in es.items()]
EVF = pd.DataFrame(EVF, columns=["evento", "muestra", "rol", "tasa_salida_con_hijos_pct", "p_pretendencias", "did_pp",
                                 "p_did", "pendiente_previa_pp_anio", "p_pend", "salto_pp", "p_salto",
                                 "cambio_pendiente_pp_anio", "p_cambio", "N"])
ESF = pd.DataFrame(ESF, columns=["evento", "muestra", "panel", "coef_pp", "ee"])
print("\nB. Flujo formal -> informal: eventos\n", EVF.round(3).to_string(index=False))
print(ESF.pivot_table(index=["evento", "panel"], columns="muestra", values="coef_pp", sort=False).round(2).to_string())

VMF = []
for Y in anios:
    pre = [a_ for a_ in anios if a_ < Y][-4:]
    post = [a_ for a_ in anios if Y <= a_ <= Y + 1]
    if len(pre) < 4:
        continue
    w = FL[FL.anio.isin(pre + post)]
    es, pF, did, pend, salto, cambio = did_es(w, pre, post)
    VMF.append([Y, "%d-%d" % (pre[0], pre[-1]), "%d-%d" % (post[0], post[-1]), 100 * did[0], 100 * did[1], did[2], pF,
                len(w)])
VMF = pd.DataFrame(VMF, columns=["Y", "paneles_pre", "paneles_post", "did_pp", "ee", "p", "p_pretendencias", "N"])
print("\nB. Flujo formal -> informal: ventana movil (total)\n", VMF.round(3).to_string(index=False))

# ---------------------------------------------------------------- C. verificaciones (entrada a la formalidad)
D = paneles_gg()
for a_ in sorted(D.anio.unique()):
    D["p_%d" % a_] = (D.anio == a_).astype(int)
CP = D[D.CAT_OCUP == 2]
VER = []
w = CP[CP.anio.isin([2010, 2011, 2012, 2013, 2014, 2016, 2017, 2018, 2019])].copy()
w["treat_x_t"] = w.treat * (w.anio - 2014)
w["treat_x_desde2015"] = w.treat * np.maximum(w.anio - 2015, 0)
fe = ["p_%d" % a_ for a_ in sorted(w.anio.unique())[1:]]
r, _, _ = mco(w, ["treat", "treat_x_t", "treat_x_desde2015"] + BASE_GG + fe + CREC, [], y="y", grupo="clu0",
              peso="PONDERA")
VER.append(["C1. 2016 recuperacion gradual (cuentapropistas, post 2016-2019)", "pendiente previa",
            100 * r["treat_x_t"][0], r["treat_x_t"][2]])
VER.append(["C1. 2016 recuperacion gradual (cuentapropistas, post 2016-2019)", "cambio de pendiente desde 2015",
            100 * r["treat_x_desde2015"][0], r["treat_x_desde2015"][2]])
for a_ in sorted(D.anio.unique()):
    D["tx_%d" % a_] = D.treat * D["p_%d" % a_]
pre, post = [2013, 2014, 2017, 2018], [2019, 2022]
w = D[D.anio.isin(pre + post)]
es, pF, did, pend, salto, cambio = did_es(w, pre, post)
VER += [["C2. Tarjeta sin el panel 2016 (total)", "p tendencias previas", np.nan, pF],
        ["C2. Tarjeta sin el panel 2016 (total)", "pendiente previa", 100 * pend[0], pend[2]],
        ["C2. Tarjeta sin el panel 2016 (total)", "dif. en dif.", 100 * did[0], did[2]]]
VER = pd.DataFrame(VER, columns=["verificacion", "estadistico", "valor_pp", "p"])
print("\nC. Verificaciones\n", VER.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for c, col, lab in (("informalidad", "#1f3b5c", "informalidad total"),
                    ("asalariado_no_registrado", "#5b8fc7", "asalariado no registrado"),
                    ("cuentapropista_no_monotributista", "#c0632b", "cuentapropista no monotributista")):
    for gr, ls in (("con hijos", "-"), ("sin hijos", "--")):
        s = NIV[NIV.grupo == gr]
        axs[0].plot(s.anio, s[c], ls=ls, color=col, lw=1.8 if c == "informalidad" else 1.3,
                    label="%s, %s" % (lab, gr))
axs[0].set_title("Ocupados del 30% mas pobre (%)", fontsize=10, loc="left")
axs[0].legend(frameon=False, fontsize=7, loc="upper right")
for c, col, lab in (("brecha_informalidad_pp", "#1f3b5c", "informalidad"), ("brecha_asal_noreg_pp", "#5b8fc7",
                    "asalariado no registrado"), ("brecha_cp_nomono_pp", "#c0632b", "cuentapropista no monotributista")):
    axs[1].plot(BR.anio, BR[c], marker="o", ms=3, color=col, lw=1.8 if c == "brecha_informalidad_pp" else 1.3, label=lab)
axs[1].fill_between(BR.anio, BR.brecha_informalidad_pp - 1.96 * BR.ee, BR.brecha_informalidad_pp + 1.96 * BR.ee,
                    color="#1f3b5c", alpha=0.12, lw=0)
for x in (2009.85, 2016.4, 2019.95, 2024.0):
    axs[1].axvline(x, color="#999999", lw=1, ls="--")
axs[1].axhline(0, color="#333333", lw=0.8)
axs[1].set_title("Brecha con hijos - sin hijos (pp, con controles)", fontsize=10, loc="left")
axs[1].legend(frameon=False, fontsize=7.5, loc="upper left")
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Informalidad de los ocupados pobres - definicion: %s" % DEFINICION, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig18_informalidad_stock%s.png" % comun.SUFIJO))

guardar({"stock_niveles": NIV, "stock_brecha": BR, "flujo_eventos": EVF, "flujo_event_study": ESF,
         "flujo_ventana": VMF, "verificaciones": VER}, "24_informalidad_stock_flujos")
print("\nListo")
