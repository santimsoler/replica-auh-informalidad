# -*- coding: utf-8 -*-
"""PNC por invalidez y transiciones a la formalidad, con las reglas de Garganta y Gasparini.

Muestra: la de Garganta y Gasparini SIN la condicion de hijos: 18-70 anios, sin educacion superior,
desocupados o informales en t, en hogares sin miembros formales, deciles 1-3 del ingreso per capita familiar.
Resultado: formal en t+1 (y por canal: asalariado registrado, cuentapropista formal). Paneles anuales del
primer semestre 2004-2024 (sin los que tocan la pandemia). Definicion de formalidad: la de la tesis
(FORMALIDAD=calib) con el orden de inscripcion de machine learning (CALIB_ML=1).

Tratamiento: la PNC por invalidez no distingue por hijos, asi que la variacion es provincial. La PNC es
incompatible con el empleo registrado (hasta la ley de 2026), y su expansion fue muy desigual entre provincias.
  dPNC_pt = PNC cada 100 habitantes en t+1 menos en t (altas netas del periodo del panel; BESS cuadro 3.6,
            poblacion fija de 2010)
Especificacion (MCO ponderado, errores agrupados por provincia):
  formal_{i,t+1} = efectos de panel + efectos de provincia + controles de G&G + crec. del producto provincial
                   + beta * dPNC_pt
beta < 0: donde mas crecen las PNC en el anio, menos informales pobres pasan a la formalidad.
1. Total y por etapa: expansion (2004-2014), meseta (2015-2019), reexpansion (2021-2024).
2. Placebo: dPNC del anio siguiente (t+1 a t+2), que no deberia afectar la transicion t -> t+1.
3. Por grupo: categoria en t (desocupado, asalariado informal, cuentapropista), sexo, edad (18-49, 50-70) y
   canal de salida (asalariado registrado, cuentapropista formal).
4. Ventana movil de 5 paneles.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import paneles_gg, pnc_invalidez, poblacion, mco, guardar, FIG

assert comun.DEFINICION == "calib", "correr con FORMALIDAD=calib CALIB_ML=1"

# ---------------------------------------------------------------- exposicion provincial
P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
W = P.pivot(index="prov", columns="anio", values="pnc100")

D = paneles_gg(desde=2004, hasta=2024)
D["dpnc"] = [W.loc[p, a + 1] - W.loc[p, a] if p in W.index and a + 1 in W.columns else np.nan
             for p, a in zip(D.prov, D.anio)]
D["dpnc_lead"] = [W.loc[p, a + 2] - W.loc[p, a + 1] if p in W.index and a + 2 in W.columns else np.nan
                  for p, a in zip(D.prov, D.anio)]
D["pnc_nivel"] = [W.loc[p, a] if p in W.index else np.nan for p, a in zip(D.prov, D.anio)]
D = D[D.dpnc.notna() & D.crec_pbg.notna()].copy()
anios = sorted(D.anio.unique())
for a in anios[1:]:
    D["p_%d" % a] = (D.anio == a).astype(int)
provs = sorted(D.prov.unique())
for pr in provs[1:]:
    D["pv_" + pr.replace(" ", "_")] = (D.prov == pr).astype(int)
FE = ["p_%d" % a for a in anios[1:]] + ["pv_" + p.replace(" ", "_") for p in provs[1:]]
CTRL = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "crec_pbg"]
D["etapa"] = np.select([D.anio <= 2014, D.anio <= 2019], ["expansion 2004-14", "meseta 2015-19"], "reexpansion 2021-24")
D["cat"] = np.select([D.ESTADO == 2, D.CAT_OCUP == 3, D.CAT_OCUP == 2], ["desocupado", "asalariado informal",
                                                                          "cuentapropista"], "otro")
print("N:", len(D), "| paneles:", anios, "| provincias:", len(provs))
print("Formal en t+1: %.1f%% | dPNC medio %.3f (desvio %.3f) cada 100 hab."
      % (100 * np.average(D.y, weights=D.PONDERA), D.dpnc.mean(), D.dpnc.std()))


def est(w, x="dpnc", y="y", extra=()):
    r, _, _ = mco(w, [x] + list(extra) + CTRL + [f for f in FE if w[f].any()], [], y=y, grupo="prov", peso="PONDERA")
    b, se, p = r[x]
    base = 100 * np.average(w[y], weights=w.PONDERA)
    return 100 * b, 100 * se, p, base, len(w)


pd.set_option("display.width", 220)
FIL = []
# 1. total y por etapa
FIL.append(("total", "todas") + est(D))
for e, g in D.groupby("etapa"):
    FIL.append(("total", e) + est(g))
# 2. placebo
g = D[D.dpnc_lead.notna()]
FIL.append(("placebo: dPNC del anio siguiente", "todas") + est(g, x="dpnc_lead"))
FIL.append(("dPNC con el placebo como control", "todas") + est(g, extra=["dpnc_lead"]))
# 3. grupos
for c, g in D.groupby("cat"):
    if c != "otro":
        FIL.append(("en t: " + c, "todas") + est(g))
        FIL.append(("en t: " + c, "expansion 2004-14") + est(g[g.etapa == "expansion 2004-14"]))
for nom, g in (("mujeres", D[D.male == 0]), ("varones", D[D.male == 1]), ("18-49", D[D.age < 50]),
               ("50-70", D[D.age >= 50])):
    FIL.append((nom, "todas") + est(g))
FIL.append(("salida: asalariado registrado", "todas") + est(D, y="y_asal"))
FIL.append(("salida: cuentapropista formal", "todas") + est(D, y="y_cp"))
R = pd.DataFrame(FIL, columns=["grupo", "etapa", "beta_pp_por_PNC_c100h", "ee", "p", "formal_t1_%", "N"])
print("\nEfecto de 1 PNC mas cada 100 habitantes (altas netas del anio) sobre la transicion a formal, en pp\n",
      R.round(3).to_string(index=False))

# 4. ventana movil
VM = []
for i in range(len(anios) - 4):
    win = anios[i:i + 5]
    g = D[D.anio.isin(win)]
    b, se, p, base, n = est(g)
    VM.append([win[0], win[-1], b, se, p, g.groupby("prov").dpnc.mean().std(), n])
VM = pd.DataFrame(VM, columns=["desde", "hasta", "beta_pp", "ee", "p", "desvio_dpnc_entre_prov", "N"])
print("\nVentana movil (5 paneles)\n", VM.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8.5, 4))
x = (VM.desde + VM.hasta) / 2
ax.plot(x, VM.beta_pp, color="#5b8fc7", lw=1.8, marker="o", ms=4)
ax.fill_between(x, VM.beta_pp - 1.96 * VM.ee, VM.beta_pp + 1.96 * VM.ee, color="#5b8fc7", alpha=0.12, lw=0)
ax.axhline(0, color="#333333", lw=0.8)
ax.set_xlabel("centro de la ventana de 5 paneles")
ax.set_ylabel("pp por 1 PNC mas cada 100 hab.")
ax.set_title("PNC por invalidez y transicion de informal a formal (30% mas pobre, sin condicion de hijos)",
             fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig23_pnc_transiciones%s.png" % comun.SUFIJO))

guardar({"estimaciones": R, "ventana_movil": VM}, "32_pnc_transiciones_gg")
print("\nListo")
