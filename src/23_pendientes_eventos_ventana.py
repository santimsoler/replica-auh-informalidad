# -*- coding: utf-8 -*-
"""Tendencias paralelas previas y cambio de pendiente en los cuatro eventos, y en ventana movil.

Muestra y especificacion de Garganta y Gasparini (do-file de los autores): 18-70 anios, sin educacion superior,
desocupados o informales (sin patrones) en hogares sin miembros formales, hogar en el 30% mas pobre del ingreso per
capita familiar; paneles anuales del primer semestre (t -> t+1); controles del do-file, PONDERA y errores
agrupados por panel x region. MCO ponderado. Definicion de formalidad: FORMALIDAD=calib. Control: crecimiento del
producto provincial entre t y t+1 y su interaccion con el grupo con hijos. Sin paneles que empiezan en 2020-2021.

Diseno: cada evento se mide en la muestra que corresponde a su pregunta. Resultado: formal en t+1.
  total G&G: toda la muestra de G&G (desocupados e informales): efecto ingreso + sustitucion;
  cuentapropistas: cuentapropistas informales en t (sustitucion pura; el trabajo mas flexible, el que deberia
    responder mas a los cambios). Principal en 2009 (junto con el total) y en 2016; comparacion en 2019 y 2024.
  2019 y 2024: el salario familiar ya alcanza a asalariados y monotributistas por igual: principal el total.
  Ventana movil: total (y cuentapropistas como comparacion).
Eventos (el primer panel post es el que cruza la fecha):
  AUH nov-2009                  pre 2004-2008, post 2009-2011
  AF monotributistas may-2016   pre 2010-2014, post 2016-2018
  Tarjeta Alimentar dic-2019    pre 2016-2018, post 2019 y 2022
  Duplicacion sin SUAF ene-2024 pre 2017-2019 y 2022, post 2023-2025
1. Event study: y = EF panel + con_hijos + sum_k d_k con_hijos x 1[panel = k] + controles, referencia = ultimo
   panel pre. Prueba conjunta de tendencias paralelas previas: d_k = 0 para todos los paneles pre (F con G-1 gl).
2. Pendientes: y = EF panel + con_hijos + a con_hijos x (anio - anio_ref) + b con_hijos x post
                   + c con_hijos x post x (anio - anio_ref) + controles
   a = pendiente previa de la brecha (tendencias paralelas: a = 0); b = salto al cruzar la fecha;
   c = cambio de pendiente despues (si el grupo con hijos se formaliza cada vez menos que el resto, c < 0).
3. Ventana movil: para cada Y, pre = 4 paneles previos, post = Y y Y+1: diferencia en diferencias, prueba de
   tendencias paralelas previas (3 interacciones con la referencia en el ultimo pre) y pendiente previa.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import paneles_gg, BASE_GG, mco, guardar, FIG, DEFINICION

EVENTOS = {"AUH (nov-2009)": ([2004, 2005, 2006, 2007, 2008], [2009, 2010, 2011]),
           "AF monotributistas (may-2016)": ([2010, 2011, 2012, 2013, 2014], [2016, 2017, 2018]),
           "Tarjeta Alimentar (dic-2019)": ([2016, 2017, 2018], [2019, 2022]),
           "Duplicacion AUH sin SUAF (ene-2024)": ([2017, 2018, 2019, 2022], [2023, 2024, 2025])}
CREC = ["crec_pbg", "treat_x_crec"]
PRINCIPAL = {"AUH (nov-2009)": ("total G&G", "cuentapropistas"), "AF monotributistas (may-2016)": ("cuentapropistas",),
             "Tarjeta Alimentar (dic-2019)": ("total G&G",), "Duplicacion AUH sin SUAF (ene-2024)": ("total G&G",)}

D = paneles_gg()
anios = sorted(D.anio.unique())
for a in anios:
    D["p_%d" % a] = (D.anio == a).astype(int)
    D["tx_%d" % a] = D.treat * D["p_%d" % a]
MUESTRAS = {"total G&G": D, "cuentapropistas": D[D.CAT_OCUP == 2]}
print("Definicion:", DEFINICION, "| paneles:", anios, "| N total:", len(D), "| N cuentapropistas:",
      len(MUESTRAS["cuentapropistas"]))


def f_conjunta(r, V, nombres, vs, G):
    idx = [nombres.index(v) for v in vs]
    th = np.array([r[v][0] for v in vs])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(vs)
    return F, stats.f.sf(F, len(vs), G - 1)


def event_study(w, pre, post, yv):
    ref = pre[-1]
    pans = sorted(w.anio.unique())
    inter = ["tx_%d" % a for a in pans if a != ref]
    r, V, nom = mco(w, ["treat"] + inter + BASE_GG + ["p_%d" % a for a in pans[1:]] + CREC, [], y=yv, grupo="clu0",
                    peso="PONDERA")
    G = w.clu0.nunique()
    pre_v = ["tx_%d" % a for a in pre if a != ref]
    F, pF = f_conjunta(r, V, nom, pre_v, G) if pre_v else (np.nan, np.nan)
    coefs = {a: (0.0, 0.0, np.nan) if a == ref else r["tx_%d" % a] for a in pans}
    return coefs, F, pF


def pendientes(w, pre, post, yv):
    ref = pre[-1]
    w = w.assign(tt=w.anio - ref, ps=w.anio.isin(post).astype(int))
    w["treat_x_t"] = w.treat * w.tt
    w["treat_x_post"] = w.treat * w.ps
    w["treat_x_post_x_t"] = w.treat * w.ps * w.tt
    pans = sorted(w.anio.unique())
    r, _, _ = mco(w, ["treat", "treat_x_t", "treat_x_post", "treat_x_post_x_t"] + BASE_GG
                  + ["p_%d" % a for a in pans[1:]] + CREC, [], y=yv, grupo="clu0", peso="PONDERA")
    return r["treat_x_t"], r["treat_x_post"], r["treat_x_post_x_t"]


# ---------------------------------------------------------------- 1 y 2. eventos
ES, PT, PEN = [], [], []
for ev, (pre, post) in EVENTOS.items():
    for mu, M in MUESTRAS.items():
        w = M[M.anio.isin(pre + post)]
        rol = "principal" if mu in PRINCIPAL[ev] else "comparacion"
        coefs, F, pF = event_study(w, pre, post, "y")
        for a, (b, se, p) in coefs.items():
            ES.append([ev, mu, rol, a, "pre" if a in pre else "post", 100 * b, 100 * se, p])
        PT.append([ev, mu, rol, ",".join(map(str, pre)), F, pF])
        a_, b_, c_ = pendientes(w, pre, post, "y")
        w2 = w.assign(post=w.anio.isin(post).astype(int))
        w2["treat_x_post"] = w2.treat * w2.post
        r, _, _ = mco(w2, ["treat", "treat_x_post"] + BASE_GG + ["p_%d" % x for x in sorted(w2.anio.unique())[1:]]
                      + CREC, [], y="y", grupo="clu0", peso="PONDERA")
        PEN.append([ev, mu, rol, 100 * r["treat_x_post"][0], r["treat_x_post"][2], 100 * a_[0], a_[2], 100 * b_[0],
                    b_[2], 100 * c_[0], c_[2], len(w)])
ES = pd.DataFrame(ES, columns=["evento", "muestra", "rol", "panel", "etapa", "coef_pp", "ee", "p"])
PT = pd.DataFrame(PT, columns=["evento", "muestra", "rol", "paneles_pre", "F_pretendencias", "p_pretendencias"])
PEN = pd.DataFrame(PEN, columns=["evento", "muestra", "rol", "did_pp", "p_did", "pendiente_previa_pp_anio",
                                 "p_pendiente_previa", "salto_pp", "p_salto", "cambio_pendiente_pp_anio",
                                 "p_cambio_pendiente", "N"])
pd.set_option("display.width", 230)
print("\n1. Event study (pp, referencia = ultimo panel pre)\n",
      ES.pivot_table(index=["evento", "panel", "etapa"], columns="muestra", values="coef_pp", sort=False).round(2)
      .to_string())
print("\nPrueba conjunta de tendencias paralelas previas\n", PT.round(3).to_string(index=False))
print("\n2. Diferencia en diferencias y pendientes\n", PEN.round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. ventana movil
VM = []
for Y in anios:
    pre = [a for a in anios if a < Y][-4:]
    post = [a for a in anios if Y <= a <= Y + 1]
    if len(pre) < 4:
        continue
    for lab, M in MUESTRAS.items():
        yv = "y"
        w = M[M.anio.isin(pre + post)].copy()
        w["post"] = w.anio.isin(post).astype(int)
        w["treat_x_post"] = w.treat * w.post
        r, _, _ = mco(w, ["treat", "treat_x_post"] + BASE_GG + ["p_%d" % a for a in sorted(w.anio.unique())[1:]] + CREC,
                      [], y=yv, grupo="clu0", peso="PONDERA")
        _, F, pF = event_study(w, pre, post, yv)
        a_, b_, c_ = pendientes(w, pre, post, yv)
        VM.append([Y, "%d-%d" % (pre[0], pre[-1]), "%d-%d" % (post[0], post[-1]), lab, 100 * r["treat_x_post"][0],
                   100 * r["treat_x_post"][1], r["treat_x_post"][2], pF, 100 * a_[0], a_[2], len(w)])
VM = pd.DataFrame(VM, columns=["Y", "paneles_pre", "paneles_post", "muestra", "did_pp", "ee", "p", "p_pretendencias",
                               "pendiente_previa_pp_anio", "p_pendiente_previa", "N"])
print("\n3. Ventana movil\n", VM.round(3).to_string(index=False))

# ---------------------------------------------------------------- figuras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"total G&G": "#1f3b5c", "cuentapropistas": "#c0632b"}
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
for ax, (ev, (pre, post)) in zip(axs.ravel(), EVENTOS.items()):
    for k, mu in enumerate(MUESTRAS):
        s = ES[(ES.evento == ev) & (ES.muestra == mu)].sort_values("panel")
        x = np.arange(len(s)) + (k - 0.5) * 0.14
        principal = mu in PRINCIPAL[ev]
        ax.errorbar(x, s.coef_pp, yerr=1.96 * s.ee.fillna(0), fmt="o-" if principal else "o--", ms=4,
                    lw=2 if principal else 1, capsize=2, color=COL[mu], alpha=1 if principal else 0.55,
                    label=mu + ("" if principal else " (comparacion)"))
    ax.set_xticks(np.arange(len(s)))
    ax.set_xticklabels([str(a) for a in s.panel], fontsize=8)
    ax.axvline(len(pre) - 0.5, color="#999999", lw=1, ls="--")
    ax.axhline(0, color="#333333", lw=0.8)
    pts = PT[PT.evento == ev].set_index("muestra").p_pretendencias
    ax.set_title("%s\np tendencias previas: total %.2f, cuentapropistas %.2f" % (ev, pts["total G&G"],
                 pts["cuentapropistas"]), fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
for ax in axs[:, 0]:
    ax.set_ylabel("con hijos x panel (pp, ref. ultimo pre)")
fig.suptitle("Formalizacion en t+1, event study por evento - definicion: %s, control PBG" % DEFINICION, fontsize=11,
             x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig16_event_study_4_eventos%s.png" % comun.SUFIJO))

fig, ax = plt.subplots(figsize=(9, 4.4))
for lab in MUESTRAS:
    s = VM[VM.muestra == lab]
    ax.plot(s.Y, s.did_pp, lw=2 if lab == "total G&G" else 1.3, color=COL[lab],
            label=lab if lab == "total G&G" else lab + " (comparacion)")
    ok = s.p_pretendencias >= 0.10
    ax.scatter(s.Y[ok], s.did_pp[ok], color=COL[lab], s=22, zorder=3)
    ax.scatter(s.Y[~ok], s.did_pp[~ok], facecolors="white", edgecolors=COL[lab], s=30, zorder=3)
t = VM[VM.muestra == "total G&G"]
ax.fill_between(t.Y, t.did_pp - 1.96 * t.ee, t.did_pp + 1.96 * t.ee, color=COL["total G&G"], alpha=0.12, lw=0)
for x, n in ((2009, "AUH"), (2016, "AF monotributistas"), (2019, "Tarjeta"), (2023, "Duplicacion")):
    ax.axvline(x, color="#999999", lw=1, ls="--")
    ax.text(x + 0.1, ax.get_ylim()[0] * 0.95, n, fontsize=7, color="#555555", rotation=90, va="bottom")
ax.axhline(0, color="#333333", lw=0.8)
ax.set_xlabel("Y: primer panel post")
ax.set_ylabel("DiD con hijos x post (pp)")
ax.set_title("Ventana movil (circulo vacio: se rechazan tendencias paralelas previas, p < 0,10)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(FIG, "fig17_ventana_pretendencias%s.png" % comun.SUFIJO))

guardar({"event_study": ES, "pretendencias": PT, "pendientes": PEN, "ventana_movil": VM}, "23_pendientes_eventos_ventana")
print("\nListo")
