# -*- coding: utf-8 -*-
"""Control por el ciclo de la construccion (despacho nacional de cemento) en los eventos y la ventana movil.

Pregunta: el resultado de la construccion en 2009 (y en 2024) puede deberse al ciclo de la obra publica (Fondo
Federal Solidario en 2009, recorte en 2024) y no a la AUH?

Disenio: el mismo del script 25 (muestra de Garganta y Gasparini, ocupados informales en t, formal en t+1,
PONDERA, errores por panel x region, controles de G&G, efectos de panel, crecimiento del producto provincial y su
interaccion con el grupo con hijos; FORMALIDAD=calib).

El cemento es una serie nacional: un valor por panel. Por eso, solo, lo absorben los efectos de panel; lo que
entra es su interaccion con el grupo con hijos (treat x crecimiento del cemento entre t y t+1), que capta si el
ciclo de la construccion afecta distinto a los padres. Un shock comun a padres y no padres ya lo saca la
diferencia en diferencias. Se reporta la correlacion entre treat x post y treat x cemento dentro de cada ventana:
si es alta, el control no se puede separar del evento.

Serie: data/cemento/despacho_cemento_anual.csv (CAMARCO en base a la AFCP; 2023-2026 empalmados con el PDF
mensual; 2026 con enero-agosto).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, BASE_GG, mco, guardar, FIG, DATA

PBG = ["crec_pbg", "treat_x_crec"]
CEM = PBG + ["treat_x_cem"]
EVENTOS = {"AUH (nov-2009)": ([2004, 2005, 2006, 2007, 2008], [2009, 2010, 2011]),
           "AF monotributistas (may-2016)": ([2010, 2011, 2012, 2013, 2014], [2016, 2017, 2018]),
           "Tarjeta Alimentar (dic-2019)": ([2016, 2017, 2018], [2019, 2022]),
           "Duplicacion AUH sin SUAF (ene-2024)": ([2017, 2018, 2019, 2022], [2023, 2024, 2025])}
MUESTRA_EV = {"AUH (nov-2009)": ("ocupados", "cuentapropistas"), "AF monotributistas (may-2016)": ("cuentapropistas",),
              "Tarjeta Alimentar (dic-2019)": ("ocupados",), "Duplicacion AUH sin SUAF (ene-2024)": ("ocupados",)}
TRAD = ["agro y mineria", "comercio", "construccion", "servicios a empresas y financieros",
        "servicios personales y reparaciones"]  # script 25

# ---------------------------------------------------------------- serie de cemento
C = pd.read_csv(os.path.join(DATA, "cemento", "despacho_cemento_anual.csv")).set_index("anio").despacho_tn
GC = 100 * np.log(C).diff()
print("Despacho de cemento (t) y crecimiento log t-1 -> t (%)\n",
      pd.DataFrame({"toneladas": C, "crec": GC.round(1)}).loc[2003:].to_string())

# ---------------------------------------------------------------- panel
D = paneles_gg()
D = D[(D.ESTADO == 1) & D.rama.notna()].copy()
D["crec_cem"] = GC.reindex(D.anio + 1).values
D["treat_x_cem"] = D.treat * D.crec_cem
D["constr"] = (D.rama == "construccion").astype(int)
D["trad"] = D.rama.isin(TRAD).astype(int)
anios = sorted(D.anio.unique())
for a in anios:
    D["p_%d" % a] = (D.anio == a).astype(int)
    D["tx_%d" % a] = D.treat * D["p_%d" % a]
    D["pc_%d" % a] = D.constr * D["p_%d" % a]
GRUPOS = {"ocupados": lambda w: w, "construccion": lambda w: w[w.constr == 1], "comercio": lambda w: w[w.rama == "comercio"],
          "ramas cp sin construccion": lambda w: w[(w.trad == 1) & (w.constr == 0)], "resto": lambda w: w[w.trad == 0]}
MUESTRAS = {"ocupados": D, "cuentapropistas": D[D.CAT_OCUP == 2]}


def did(w, pre, post, ctl):
    pans = sorted(w.anio.unique())
    fe = ["p_%d" % a for a in pans[1:]]
    w = w.assign(post=w.anio.isin(post).astype(int))
    w["treat_x_post"] = w.treat * w.post
    r, _, _ = mco(w, ["treat", "treat_x_post"] + BASE_GG + fe + ctl, [], y="y", grupo="clu0", peso="PONDERA")
    ref = pre[-1]
    inter = ["tx_%d" % a for a in pans if a != ref]
    # en el event study, treat x cemento es colineal con las interacciones por panel: va sin el
    r2, V, nom = mco(w, ["treat"] + inter + BASE_GG + fe + PBG, [], y="y", grupo="clu0", peso="PONDERA")
    pv = ["tx_%d" % a for a in pre if a != ref]
    idx = [nom.index(v) for v in pv]
    th = np.array([r2[v][0] for v in pv])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(pv)
    t = w[w.treat == 1]
    rho = np.corrcoef(t.post, t.crec_cem)[0, 1]
    out = {"did": 100 * r["treat_x_post"][0], "ee": 100 * r["treat_x_post"][1], "p": r["treat_x_post"][2],
           "p_pretend": stats.f.sf(F, len(pv), w.clu0.nunique() - 1), "corr_post_cem": rho, "N": len(w)}
    if "treat_x_cem" in ctl:
        out["coef_cem"] = 100 * r["treat_x_cem"][0]
        out["p_cem"] = r["treat_x_cem"][2]
    return out


def triple(w, post, ctl):
    """Construccion contra el resto de los ocupados: con hijos x post x construccion."""
    pans = sorted(w.anio.unique())
    w = w.assign(post=w.anio.isin(post).astype(int))
    w["treat_x_post"] = w.treat * w.post
    w["treat_x_constr"] = w.treat * w.constr
    w["txpxc"] = w.treat_x_post * w.constr
    w["constr_x_crec"] = w.constr * w.crec_pbg
    xs = (["treat", "constr", "treat_x_constr", "treat_x_post", "txpxc"] + BASE_GG + ["p_%d" % a for a in pans[1:]]
          + ["pc_%d" % a for a in pans[1:]] + ctl + ["constr_x_crec"])
    if "treat_x_cem" in ctl:
        w["txcxc"] = w.treat_x_cem * w.constr
        xs.append("txcxc")
    r, _, _ = mco(w, xs, [], y="y", grupo="clu0", peso="PONDERA")
    return 100 * r["txpxc"][0], r["txpxc"][2]


# ---------------------------------------------------------------- 1. eventos
EV = []
for ev, (pre, post) in EVENTOS.items():
    for mu in MUESTRA_EV[ev]:
        w = MUESTRAS[mu][MUESTRAS[mu].anio.isin(pre + post)]
        for gr, f in GRUPOS.items():
            g = f(w)
            if g.treat.sum() < 150:
                continue
            a, b = did(g, pre, post, PBG), did(g, pre, post, CEM)
            EV.append([ev, mu, gr, a["did"], a["p"], b["did"], b["p"], b["coef_cem"], b["p_cem"], a["p_pretend"],
                       a["corr_post_cem"], a["N"]])
        t0, p0 = triple(w, post, PBG)
        t1, p1 = triple(w, post, CEM)
        EV.append([ev, mu, "triple: construccion vs resto", t0, p0, t1, p1, np.nan, np.nan, np.nan, np.nan, len(w)])
EV = pd.DataFrame(EV, columns=["evento", "muestra", "grupo", "did_pbg_pp", "p_pbg", "did_pbg_cem_pp", "p_pbg_cem",
                               "treat_x_cem_pp_por_punto", "p_treat_x_cem", "p_pretend", "corr_post_cem", "N"])
pd.set_option("display.width", 250)
print("\n1. Eventos: PBG contra PBG + cemento (pp)\n", EV.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. ventana movil
VM = []
for Y in anios:
    pre = [a for a in anios if a < Y][-4:]
    post = [a for a in anios if Y <= a <= Y + 1]
    if len(pre) < 4:
        continue
    w = D[D.anio.isin(pre + post)]
    for gr in ("ocupados", "construccion", "comercio"):
        g = GRUPOS[gr](w)
        a, b = did(g, pre, post, PBG), did(g, pre, post, CEM)
        VM.append([Y, gr, a["did"], a["ee"], a["p"], b["did"], b["ee"], b["p"], b["coef_cem"], b["p_cem"],
                   a["p_pretend"], a["corr_post_cem"]])
VM = pd.DataFrame(VM, columns=["Y", "grupo", "did_pbg_pp", "ee_pbg", "p_pbg", "did_pbg_cem_pp", "ee_pbg_cem", "p_pbg_cem",
                               "treat_x_cem_pp_por_punto", "p_treat_x_cem", "p_pretend", "corr_post_cem"])
print("\n2. Ventana movil\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, gr in zip(axs, ("ocupados", "construccion", "comercio")):
    v = VM[VM.grupo == gr]
    for c, e, col, lab in (("did_pbg_pp", "ee_pbg", "#5b8fc7", "PBG"), ("did_pbg_cem_pp", "ee_pbg_cem", "#c0632b", "PBG + cemento")):
        ax.plot(v.Y, v[c], color=col, lw=1.8, marker="o", ms=4, label=lab)
        ax.fill_between(v.Y, v[c] - 1.96 * v[e], v[c] + 1.96 * v[e], color=col, alpha=0.10, lw=0)
    for x in (2009, 2016, 2019, 2024):
        ax.axvline(x, color="#999999", lw=1, ls="--")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_title(gr, fontsize=10, loc="left")
    ax.set_xticks(range(2008, 2026, 4))
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("DiD con hijos x post (pp)")
axs[0].legend(frameon=False, fontsize=8)
fig.supxlabel("Y: primer panel post", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig20_control_cemento%s.png" % comun.SUFIJO))

guardar({"cemento": pd.DataFrame({"toneladas": C, "crec": GC}).reset_index(), "eventos": EV, "ventana_movil": VM},
        "26_control_cemento")
print("\nListo")
