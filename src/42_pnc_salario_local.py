# -*- coding: utf-8 -*-
"""PNC y empleo registrado: el efecto es mayor donde la pension pesa mas frente al salario local?

Hipotesis (costo de vida / precio relativo): la PNC es un monto nacional (70% del haber minimo). Donde los salarios
registrados son bajos, la pension representa una parte mayor de lo que se gana trabajando en blanco y el
incentivo a no registrarse es mas fuerte; en los grandes aglomerados, con salarios y costo de vida mas altos,
dejar la formalidad por la pension no se justifica.

Salario local: mediana de la remuneracion del empleo asalariado registrado privado del departamento (CEP XXI,
SIPA), promedio de 2014 (primer anio disponible). Valor relativo de la pension: PNC de 2014 (aprox. 70% del
haber minimo promedio del anio, unos $2.340) sobre ese salario.
Disenio: la diferencia larga 2010-2022 del script 37b con la exposicion a PNC por invalidez (censos, sin
mujeres con 7 hijos o mas), efectos de provincia, nivel inicial y tendencia 2001-2010 como controles,
ponderado, errores por provincia, aleatorizacion dentro de la provincia. Interaccion del cambio de PNC con:
  (a) el valor relativo de la pension (estandarizado), (b) terciles del salario local.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import DATA, guardar, FIG, mco

rng = np.random.default_rng(2026)
CEN = os.path.join(DATA, "censo")
PNC_2014 = 0.7 * (2 * 2757.13 + 6 * 3231.63 + 4 * 3821.73) / 12   # haber minimo 2014 (ene-feb, mar-ago, sep-dic)
PROV_COD = {2: "caba", 6: "buenos aires", 10: "catamarca", 14: "cordoba", 18: "corrientes", 22: "chaco", 26: "chubut",
            30: "entre rios", 34: "formosa", 38: "jujuy", 42: "la pampa", 46: "la rioja", 50: "mendoza", 54: "misiones",
            58: "neuquen", 62: "rio negro", 66: "salta", 70: "san juan", 74: "san luis", 78: "santa cruz",
            82: "santa fe", 86: "santiago del estero", 90: "tucuman", 94: "tierra del fuego"}


def censo(anio):
    d = pd.read_csv(os.path.join(CEN, "censo%d_dpto_aglo.csv" % anio))
    d = d[d.dpto > 0].copy()
    d["dpto"] = np.where(d.dpto // 1000 == 2, 2000, d.dpto)
    if "pnc_inv18_59" not in d:
        d["pnc_inv18_59"] = 0.0
    t = d.groupby("dpto").sum(numeric_only=True)
    return pd.DataFrame({"pnc": 100 * t.pnc_inv18_59 / t.pob18_59, "formal_ocup": 100 * t.formal18_64 / t.ocup18_64,
                         "formal_pob": 100 * t.formal18_64 / t.pob18_64, "pob18_64": t.pob18_64})


c01, c10, c22 = censo(2001), censo(2010), censo(2022)
P = c10.join(c22, lsuffix="_10", rsuffix="_22", how="inner").join(c01[["formal_ocup", "formal_pob"]].add_suffix("_01"))
P = P[P.pob18_64_10 > 500]
P["prov"] = (P.index // 1000).map(PROV_COD)
P["d_pnc"] = P.pnc_22 - P.pnc_10
for v in ("formal_ocup", "formal_pob"):
    P["d_" + v] = P[v + "_22"] - P[v + "_10"]
    P["pre_" + v] = P[v + "_10"] - P[v + "_01"]

W = pd.read_csv(os.path.join(DATA, "cep", "w_median_depto_priv.csv"))
W = W[(W.fecha.str[:4] == "2014") & (W.w_median > 0) & W.codigo_departamento_indec.notna()]
W["dpto"] = W.codigo_departamento_indec.astype(int)
W["dpto"] = np.where(W.dpto // 1000 == 2, 2000, W.dpto)
SAL = W.groupby("dpto").w_median.mean()
P["salario"] = SAL
P = P.dropna(subset=["salario", "pre_formal_ocup"])
P["valor_rel"] = PNC_2014 / P.salario
P["vr_std"] = (P.valor_rel - np.average(P.valor_rel, weights=P.pob18_64_10)) / P.valor_rel.std()
P["tercil"] = pd.qcut(P.salario, 3, labels=["salario bajo", "salario medio", "salario alto"])
print("Departamentos con salario: %d | PNC 2014 = $%.0f | valor relativo de la pension: mediana %.2f, p10 %.2f, p90 %.2f"
      % (len(P), PNC_2014, P.valor_rel.median(), P.valor_rel.quantile(.1), P.valor_rel.quantile(.9)))
print(P.groupby("tercil", observed=True).agg(salario=("salario", "median"), valor_rel=("valor_rel", "median"),
                                             d_pnc=("d_pnc", "mean"), n=("salario", "size")).round(2).to_string())
cor = P[P.prov == "corrientes"].copy()
print("\nCorrientes:", cor.sort_values("valor_rel")[["salario", "valor_rel", "d_pnc"]].round(2).tail(8).to_string())


def reg(w, y, xs, perm_cols=(), nperm=499):
    w = w.copy()
    provs = sorted(w.prov.unique())
    fe = []
    for pr in provs[1:]:
        c = "pv_" + pr.replace(" ", "_")
        w[c] = (w.prov == pr).astype(int)
        fe.append(c)
    r, _, _ = mco(w, xs + fe, [], y=y, grupo="prov", peso="pob18_64_10")
    pri = {}
    if perm_cols:
        sims = []
        for _ in range(nperm):
            w2 = w.copy()
            sh = w.groupby("prov").d_pnc.transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
            w2["d_pnc"] = sh
            for c, h in perm_cols:
                w2[c] = sh * w2[h]
            rr = mco(w2, xs + fe, [], y=y, grupo="prov", peso="pob18_64_10")[0]
            sims.append([rr[c][0] for c, _ in perm_cols])
        sims = np.array(sims)
        for i, (c, _) in enumerate(perm_cols):
            pri[c] = np.mean(np.abs(sims[:, i]) >= abs(r[c][0]) - 1e-12)
    return r, pri


FIL = []
for y in ("d_formal_ocup", "d_formal_pob"):
    v = y[2:]
    ctrl = [v + "_10", "pre_" + v]
    w = P.copy()
    w["x_vr"] = w.d_pnc * w.vr_std
    r, pri = reg(w, y, ["d_pnc", "x_vr", "vr_std"] + ctrl, perm_cols=[("x_vr", "vr_std")])
    FIL.append([y, "continuo: + 1 desvio de valor relativo", r["d_pnc"][0], r["x_vr"][0], r["x_vr"][2], pri["x_vr"]])
    for t in ("salario bajo", "salario medio"):
        w["H"] = (w.tercil == t).astype(float)
        w["x_t"] = w.d_pnc * w.H
        r, pri = reg(w, y, ["d_pnc", "x_t", "H"] + ctrl, perm_cols=[("x_t", "H")], nperm=299)
        FIL.append([y, "tercil %s contra salario alto" % t, r["d_pnc"][0], r["x_t"][0], r["x_t"][2], pri["x_t"]])
    # efecto por tercil
    for t in ("salario bajo", "salario medio", "salario alto"):
        g = P[P.tercil == t]
        r, _ = reg(g, y, ["d_pnc"] + ctrl)
        FIL.append([y, "solo tercil " + t, r["d_pnc"][0], np.nan, r["d_pnc"][2], np.nan])
    print("  listo:", y)
R = pd.DataFrame(FIL, columns=["resultado", "especificacion", "efecto_base", "interaccion", "p_cluster", "p_RI"])
pd.set_option("display.width", 220)
print("\nEfecto del cambio de PNC (pp de empleo registrado por pp de PNC) segun el salario local\n", R.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4))
t = R[R.especificacion.str.startswith("solo tercil") & (R.resultado == "d_formal_ocup")]
ax.bar(range(3), t.efecto_base, color=["#c0632b", "#d9a27e", "#5b8fc7"], width=0.55)
ax.set_xticks(range(3))
ax.set_xticklabels(["salario local bajo", "medio", "alto"])
ax.axhline(0, color="#333333", lw=0.8)
ax.set_ylabel("pp de empleo registrado / ocupados\npor pp de PNC por invalidez")
ax.set_title("Efecto de la expansion de PNC segun el salario registrado del departamento", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig30_pnc_salario_local%s.png" % comun.SUFIJO))
guardar({"estimaciones": R, "departamentos": P.reset_index()}, "42_pnc_salario_local")
print("\nListo")
