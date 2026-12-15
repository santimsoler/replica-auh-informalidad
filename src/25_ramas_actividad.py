# -*- coding: utf-8 -*-
"""Heterogeneidad por rama de actividad: incentivos monetarios en ramas tradicionalmente cuentapropistas.

Hipotesis: en las ramas donde el trabajo por cuenta propia es la norma, el trabajador puede elegir no registrarse
para seguir cobrando la AUH (incentivo monetario); la menor formalizacion deberia concentrarse ahi y no en las
ramas con relaciones asalariadas y convenios colectivos.

Muestra: la de Garganta y Gasparini (18-70 anios, sin educacion superior, informales en hogares sin miembros
formales, hogar en el 30% mas pobre del ingreso per capita familiar), restringida a los OCUPADOS informales en t
(los desocupados no tienen rama). Rama en t, compatibilizada entre los dos clasificadores de la EPH
(comun.rama_comun). Resultado: formal en t+1. PONDERA, errores por panel x region, controles de G&G, crecimiento
del producto provincial (y su interaccion con el grupo con hijos). Definicion de formalidad: FORMALIDAD=calib.

Ramas tradicionalmente cuentapropistas: las de mayor proporcion de cuentapropistas entre los ocupados del 30% mas
pobre en 2004-2008 (antes de la AUH), por encima del promedio.
1. Eventos (mismo diseno del script 23): 2009 ocupados y cuentapropistas; 2016 cuentapropistas; 2019 y 2024
   ocupados. Para cada evento: diferencia en diferencias en las ramas cuentapropistas y en el resto, con su prueba
   de tendencias previas, y triple diferencia (con hijos x post x rama cuentapropista). Ademas, por rama.
2. Ventana movil por grupo de ramas.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, cargar_eph, existe_eph, BASE_GG, mco, guardar, FIG, DEFINICION

CREC = ["crec_pbg", "treat_x_crec"]
EVENTOS = {"AUH (nov-2009)": ([2004, 2005, 2006, 2007, 2008], [2009, 2010, 2011]),
           "AF monotributistas (may-2016)": ([2010, 2011, 2012, 2013, 2014], [2016, 2017, 2018]),
           "Tarjeta Alimentar (dic-2019)": ([2016, 2017, 2018], [2019, 2022]),
           "Duplicacion AUH sin SUAF (ene-2024)": ([2017, 2018, 2019, 2022], [2023, 2024, 2025])}
MUESTRA_EV = {"AUH (nov-2009)": ("ocupados", "cuentapropistas"), "AF monotributistas (may-2016)": ("cuentapropistas",),
              "Tarjeta Alimentar (dic-2019)": ("ocupados",), "Duplicacion AUH sin SUAF (ene-2024)": ("ocupados",)}

# ---------------------------------------------------------------- ramas tradicionalmente cuentapropistas
filas = []
for y in range(2004, 2009):
    for q in (1, 2):
        if existe_eph(y, q):
            d = cargar_eph(y, q)
            o = d[(d.ESTADO == 1) & d.CAT_OCUP.isin([2, 3]) & d.DECCFR.between(1, 3) & d.CH06.between(18, 70)]
            filas.append(o[["rama", "CAT_OCUP", "PONDERA"]])
P = pd.concat(filas)
P["cp"] = (P.CAT_OCUP == 2).astype(float)
TAB = P.groupby("rama").apply(lambda g: pd.Series({"share_cuentapropistas": 100 * np.average(g.cp, weights=g.PONDERA),
                                                   "peso_en_ocupados": 100 * g.PONDERA.sum() / P.PONDERA.sum()}))
prom = 100 * np.average(P.cp, weights=P.PONDERA)
TRAD = TAB[(TAB.share_cuentapropistas > prom) & (TAB.peso_en_ocupados > 2)].index.tolist()
TAB["tradicional_cuentapropista"] = TAB.index.isin(TRAD)
pd.set_option("display.width", 230)
print("Ramas (ocupados del 30%% mas pobre, 2004-2008); promedio de cuentapropistas: %.1f%%\n" % prom,
      TAB.sort_values("share_cuentapropistas", ascending=False).round(1).to_string())

# ---------------------------------------------------------------- panel
D = paneles_gg()
D = D[(D.ESTADO == 1) & D.rama.notna()].copy()
D["trad"] = D.rama.isin(TRAD).astype(int)
anios = sorted(D.anio.unique())
for a in anios:
    D["p_%d" % a] = (D.anio == a).astype(int)
    D["tx_%d" % a] = D.treat * D["p_%d" % a]
    D["pr_%d" % a] = D.trad * D["p_%d" % a]
MUESTRAS = {"ocupados": D, "cuentapropistas": D[D.CAT_OCUP == 2]}
print("\nN ocupados informales:", len(D), "| en ramas cuentapropistas: %.0f%%" % (100 * D.trad.mean()))


def did(w, pre, post):
    """Diferencia en diferencias y prueba de tendencias previas (referencia: ultimo panel pre)."""
    pans = sorted(w.anio.unique())
    fe = ["p_%d" % a for a in pans[1:]]
    w = w.assign(post=w.anio.isin(post).astype(int))
    w["treat_x_post"] = w.treat * w.post
    r, _, _ = mco(w, ["treat", "treat_x_post"] + BASE_GG + fe + CREC, [], y="y", grupo="clu0", peso="PONDERA")
    ref = pre[-1]
    inter = ["tx_%d" % a for a in pans if a != ref]
    r2, V, nom = mco(w, ["treat"] + inter + BASE_GG + fe + CREC, [], y="y", grupo="clu0", peso="PONDERA")
    pv = ["tx_%d" % a for a in pre if a != ref]
    idx = [nom.index(v) for v in pv]
    th = np.array([r2[v][0] for v in pv])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pv)
    return r["treat_x_post"], stats.f.sf(F, len(pv), w.clu0.nunique() - 1), len(w)


def triple(w, post):
    pans = sorted(w.anio.unique())
    w = w.assign(post=w.anio.isin(post).astype(int))
    w["treat_x_post"] = w.treat * w.post
    w["treat_x_trad"] = w.treat * w.trad
    w["treat_x_post_x_trad"] = w.treat_x_post * w.trad
    w["trad_x_crec"] = w.trad * w.crec_pbg
    xs = (["treat", "trad", "treat_x_trad", "treat_x_post", "treat_x_post_x_trad"] + BASE_GG
          + ["p_%d" % a for a in pans[1:]] + ["pr_%d" % a for a in pans[1:]] + CREC + ["trad_x_crec"])
    r, _, _ = mco(w, xs, [], y="y", grupo="clu0", peso="PONDERA")
    return r["treat_x_post_x_trad"]


# ---------------------------------------------------------------- 1. eventos
EV, RA = [], []
for ev, (pre, post) in EVENTOS.items():
    for mu in MUESTRA_EV[ev]:
        M = MUESTRAS[mu]
        w = M[M.anio.isin(pre + post)]
        fila = [ev, mu]
        for grupo, g in (("ramas cuentapropistas", w[w.trad == 1]), ("resto", w[w.trad == 0])):
            (b, se, p), pF, n = did(g, pre, post)
            fila += [100 * b, p, pF, n]
        b, se, p = triple(w, post)
        EV.append(fila + [100 * b, p])
        for rama, g in w.groupby("rama"):
            if g.treat.sum() >= 150 and g.anio.nunique() == len(pre + post):
                (b, se, p), pF, n = did(g, pre, post)
                RA.append([ev, mu, rama, rama in TRAD, 100 * b, 100 * se, p, pF, n])
EV = pd.DataFrame(EV, columns=["evento", "muestra", "did_ramas_cp_pp", "p_ramas_cp", "p_pretend_ramas_cp", "N_ramas_cp",
                               "did_resto_pp", "p_resto", "p_pretend_resto", "N_resto", "triple_dif_pp", "p_triple"])
RA = pd.DataFrame(RA, columns=["evento", "muestra", "rama", "tradicional_cp", "did_pp", "ee", "p", "p_pretend", "N"])
print("\n1. Eventos: ramas tradicionalmente cuentapropistas vs resto (pp)\n", EV.round(3).to_string(index=False))
print("\nPor rama\n", RA.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. ventana movil
VM = []
for Y in anios:
    pre = [a for a in anios if a < Y][-4:]
    post = [a for a in anios if Y <= a <= Y + 1]
    if len(pre) < 4:
        continue
    w = D[D.anio.isin(pre + post)]
    fila = [Y, "%d-%d" % (pre[0], pre[-1]), "%d-%d" % (post[0], post[-1])]
    for g in (w[w.trad == 1], w[w.trad == 0]):
        (b, se, p), pF, n = did(g, pre, post)
        fila += [100 * b, 100 * se, p, pF]
    b, se, p = triple(w, post)
    VM.append(fila + [100 * b, p])
VM = pd.DataFrame(VM, columns=["Y", "paneles_pre", "paneles_post", "did_ramas_cp_pp", "ee_cp", "p_cp", "p_pretend_cp",
                               "did_resto_pp", "ee_resto", "p_resto", "p_pretend_resto", "triple_dif_pp", "p_triple"])
print("\n2. Ventana movil (ocupados)\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4.4))
for c, e, pp, col, lab in (("did_ramas_cp_pp", "ee_cp", "p_pretend_cp", "#c0632b", "ramas tradicionalmente cuentapropistas"),
                           ("did_resto_pp", "ee_resto", "p_pretend_resto", "#5b8fc7", "resto de las ramas")):
    ax.plot(VM.Y, VM[c], color=col, lw=1.8, label=lab)
    ok = VM[pp] >= 0.10
    ax.scatter(VM.Y[ok], VM[c][ok], color=col, s=22, zorder=3)
    ax.scatter(VM.Y[~ok], VM[c][~ok], facecolors="white", edgecolors=col, s=30, zorder=3)
    ax.fill_between(VM.Y, VM[c] - 1.96 * VM[e], VM[c] + 1.96 * VM[e], color=col, alpha=0.10, lw=0)
for x, n in ((2009, "AUH"), (2016, "AF monotributistas"), (2019, "Tarjeta"), (2023, "Duplicacion")):
    ax.axvline(x, color="#999999", lw=1, ls="--")
    ax.text(x + 0.1, ax.get_ylim()[0] * 0.95, n, fontsize=7, color="#555555", rotation=90, va="bottom")
ax.axhline(0, color="#333333", lw=0.8)
ax.set_xlabel("Y: primer panel post")
ax.set_xticks(range(2008, 2026, 2))
ax.set_ylabel("DiD con hijos x post (pp)")
ax.set_title("Ocupados informales pobres, por rama (circulo vacio: no pasa la prueba de tendencias previas)",
             fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(FIG, "fig19_ramas_ventana%s.png" % comun.SUFIJO))

guardar({"ramas": TAB.reset_index(), "eventos": EV, "por_rama": RA, "ventana_movil": VM}, "25_ramas_actividad")
print("\nListo")
