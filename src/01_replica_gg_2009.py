# -*- coding: utf-8 -*-
"""Replica de Garganta y Gasparini (2015) con sus datos: EPH continua, primer semestre 2005-2011.

Seis paneles anuales (2005-06 ... 2010-11), una observacion por persona y panel; cuatro previos a
la AUH (diciembre de 2009) y dos posteriores. Se compara cada resultado con el publicado en el
Documento de Trabajo CEDLAS N. 133 y se agregan controles por PNC por invalidez:

  (4) algun miembro del hogar cobra jubilacion o pension (V2_M > 0, incluye PNC)
  (5) intensidad provincial de PNC por invalidez (cada 100 hab., pob. 2010): nivel en t, aumento
      entre t y t+1, y sus interacciones con el grupo tratado
  (6) = (5) sin desocupados
  (7) excluye los hogares que ya cobran alguna pension
"""
import numpy as np
import pandas as pd
from comun import (panel_anual_primer_semestre, mco, probit, wald, pnc_invalidez, poblacion, guardar)

D = panel_anual_primer_semestre(range(2005, 2011))
D["post"] = (D.anio >= 2009).astype(int)
D["treat_x_post"] = D.treat * D.post

# ---------------------------------------------------------------- PNC provincial
P = pnc_invalidez()
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
pnc = P.set_index(["prov", "anio"]).pnc100
D["pnc_t"] = [pnc.get((p, a), np.nan) for p, a in zip(D.prov, D.anio)]
D["d_pnc"] = [pnc.get((p, a + 1), np.nan) - pnc.get((p, a), np.nan) for p, a in zip(D.prov, D.anio)]
D["treat_x_pnc_t"] = D.treat * D.pnc_t
D["treat_x_dpnc"] = D.treat * D.d_pnc

# ---------------------------------------------------------------- Cuadro 1
pre = D[D.post == 0]
c1 = pre.groupby("treat")[["age", "male", "jefe", "married", "IPCF", "n_kids"]].mean().T
c1.columns = ["control", "tratados"]
c1 = c1[["tratados", "control"]]
c1.loc["observaciones"] = [(pre.treat == 1).sum(), (pre.treat == 0).sum()]
c1["paper_tratados"] = [36.00, 0.552, 0.51, 0.62, 140, 2.72, 9380]
c1["paper_control"] = [44.43, 0.596, 0.53, 0.43, 164, 0.00, 1930]
c1 = c1.reset_index().rename(columns={"index": "variable"})
print("CUADRO 1 - pre-AUH, replica vs. paper\n", c1.round(3).to_string(index=False))

# ---------------------------------------------------------------- tasas por panel
tasas = (D.groupby(["anio", "treat"]).y.agg(["mean", "count"]).unstack())
tasas.columns = ["tasa_sin_hijos", "tasa_con_hijos", "n_sin_hijos", "n_con_hijos"]
tasas[["tasa_sin_hijos", "tasa_con_hijos"]] *= 100
tasas = tasas.reset_index()
tasas["panel"] = tasas.anio.astype(str) + "-" + (tasas.anio + 1).astype(str)
print("\nTasa de formalizacion (%) por panel\n", tasas.round(1).to_string(index=False))

# ---------------------------------------------------------------- tendencias paralelas previas
Pp = D[D.post == 0].copy()
txs = []
for a in sorted(Pp.anio.unique())[1:]:
    Pp["tx%d" % a] = Pp.treat * (Pp.anio == a)
    txs.append("tx%d" % a)
r, V, nom = mco(Pp, ["treat"] + txs, ["anio"])
F, pF = wald(r, V, nom, txs)
print("\nTendencias paralelas previas: F(%d) = %.2f, p = %.3f  (el DT 133 no reporta un test formal)" % (len(txs), F, pF))

# ---------------------------------------------------------------- Cuadro 2 y controles PNC
BASE = ["treat", "post", "treat_x_post"]
CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids"]
FE2 = ["NIVEL_ED", "REGION", "anio"]
FE3 = FE2 + ["sector", "PP04C"]
PNC = ["pnc_t", "d_pnc", "treat_x_pnc_t", "treat_x_dpnc"]
S = D[D.unemp == 0]
especs = [
    ("(1) sin controles", D, BASE, [], -0.0765, 0.108),
    ("(2) controles + EF anio y region", D, BASE + CTRL, FE2, -0.0695, 0.152),
    ("(3) sin desocupados + sector y tamanio", S, BASE + CTRL, FE3, -0.0821, 0.186),
    ("(4) = (2) + pension en el hogar", D, BASE + CTRL + ["hh_pension"], FE2, np.nan, np.nan),
    ("(5) = (2) + pension + PNC provincial", D.dropna(subset=PNC), BASE + CTRL + ["hh_pension"] + PNC, FE2, np.nan, np.nan),
    ("(6) = (3) + pension + PNC provincial", S.dropna(subset=PNC), BASE + CTRL + ["hh_pension"] + PNC, FE3, np.nan, np.nan),
    ("(7) = (2) sin hogares con pension", D[D.hh_pension == 0], BASE + CTRL, FE2, np.nan, np.nan),
]
filas = []
for i, (nombre, d, cont, dums, paper, paper_post) in enumerate(especs):
    r, _, _ = mco(d, cont, dums)
    b, se, p = r["treat_x_post"]
    tp = r.get("treat_x_dpnc", (np.nan, np.nan, np.nan))
    me = probit(d, cont, dums, efecto_marginal=True)[1] if i < 3 else (np.nan, np.nan, np.nan)
    filas.append([nombre, b, se, p, 2.80 * se, *me, r["post"][0] if "post" in r else np.nan, paper, paper_post,
                  tp[0], tp[2], len(d)])
C2 = pd.DataFrame(filas, columns=["especificacion", "mco_treat_x_post", "ee", "p", "efecto_minimo_detectable",
                                  "probit_efecto_marginal", "ee_em", "p_em", "post", "paper_treat_x_post",
                                  "paper_post", "treat_x_aumento_pnc", "p_treat_x_aumento_pnc", "N"])
print("\nCUADRO 2 - efecto de la AUH 2009 (MCO y efecto marginal del probit, que es lo que reporta el paper)\n",
      C2.round(4).to_string(index=False))
bp, sp, pp = probit(S, BASE + CTRL, FE3)

# ---------------------------------------------------------------- con ponderadores de la EPH (PONDERA)
# El DT 133 no dice si se usaron. Con PONDERA del primer trimestre del panel, MCO ponderado.
tasas_p = (D.groupby(["anio", "treat"]).apply(lambda g: 100 * np.average(g.y, weights=g.PONDERA)).unstack())
tasas_p.columns = ["tasa_sin_hijos_ponderada", "tasa_con_hijos_ponderada"]
tasas_p = tasas_p.reset_index()
print("\nTasa de formalizacion ponderada (%) por panel\n", tasas_p.round(1).to_string(index=False))
fp = []
for nombre, d, cont, dums, paper, paper_post in especs[:3]:
    r, _, _ = mco(d, cont, dums, peso="PONDERA")
    b, se, p = r["treat_x_post"]
    fp.append([nombre, b, se, p, r["post"][0] if "post" in r else np.nan, paper, paper_post, len(d)])
C2P = pd.DataFrame(fp, columns=["especificacion", "mco_ponderado_treat_x_post", "ee", "p", "post",
                                "paper_treat_x_post", "paper_post", "N"])
print("\nCUADRO 2 con PONDERA\n", C2P.round(4).to_string(index=False))

# ---------------------------------------------------------------- PNC y formalizacion de la poblacion del paper
# Informales y desocupados pobres (deciles 1-3), con y sin hijos: formal en t+1 sobre el nivel de PNC por
# invalidez de la provincia en t y su aumento entre t y t+1 (cada 100 hab.), con EF de provincia y de anio.
# Se identifica con la variacion dentro de cada provincia; errores agrupados por provincia.
pn = []
for nombre, d in (("todos", D), ("sin hijos (grupo de control)", D[D.treat == 0]),
                  ("con hijos (tratados)", D[D.treat == 1])):
    d = d.dropna(subset=["pnc_t", "d_pnc"])
    r, _, _ = mco(d, ["pnc_t", "d_pnc"] + [c for c in CTRL if not (d.treat.nunique() == 1 and c == "n_kids")],
                  ["NIVEL_ED", "prov", "anio"], grupo="prov")
    for v in ("pnc_t", "d_pnc"):
        pn.append([nombre, v, *r[v], d.prov.nunique(), len(d)])
PN = pd.DataFrame(pn, columns=["muestra", "variable", "coef", "ee", "p", "provincias", "N"])
PN["sd_variable"] = PN.variable.map({"pnc_t": D.pnc_t.std(), "d_pnc": D.d_pnc.std()})
PN["efecto_1DE_pp"] = 100 * PN.coef * PN.sd_variable
print("\nPNC provincial y formalizacion de la poblacion del paper (2005-2011)\n", PN.round(4).to_string(index=False))

# ---------------------------------------------------------------- placebos (DT 133, Cuadro 4, 30% mas pobre)
# Panel A: post = panel 2008-09, con los cuatro paneles previos (paper: 0,0259, ee 0,0401, N = 9.094)
# Panel B: post = panel 2007-08, con los paneles 2005-06 a 2007-08 (paper: -0,00928, ee 0,0324, N = 6.992)
pl = []
for corte, paper in ((2008, 0.0259), (2007, -0.00928)):
    d = S[(S.post == 0) & (S.anio <= corte)].copy()
    d["post"] = (d.anio >= corte).astype(int)
    d["treat_x_post"] = d.treat * d.post
    r, _, _ = mco(d, BASE + CTRL, FE3)
    pl.append(["placebo AUH en %d" % corte, *r["treat_x_post"], paper, len(d)])
PL = pd.DataFrame(pl, columns=["chequeo", "coef", "ee", "p", "paper", "N"])
print("\nPlacebos\n", PL.round(4).to_string(index=False))

pnc_desc = D.groupby(["anio", "treat"]).agg(pnc_t=("pnc_t", "mean"), aumento_pnc=("d_pnc", "mean"),
                                            pension_hogar=("hh_pension", "mean")).reset_index()
guardar({"cuadro1": c1, "tasas": tasas, "cuadro2_pnc": C2, "tasas_ponderadas": tasas_p, "cuadro2_ponderado": C2P, "placebos": PL, "pnc_muestra": pnc_desc, "pnc_formalizacion": PN,
         "tendencias": pd.DataFrame([["tendencias paralelas previas (no reportado en el DT 133)", F, pF]],
                                    columns=["test", "F", "p"]),
         "probit": pd.DataFrame([["(3) probit, coeficiente", bp, sp, pp]], columns=["especificacion", "coef", "ee", "p"])},
        "01_replica_gg_2009")
print("\nListo: results/01_replica_gg_2009.xlsx")
