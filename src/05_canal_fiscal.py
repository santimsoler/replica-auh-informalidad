# -*- coding: utf-8 -*-
"""Canal AUH vs. canal fiscal: el recorte de transferencias no automaticas de 2024 golpeo a las
mismas provincias pobres con alta cobertura de AUH. Se pone a competir ambas exposiciones.

Exposicion fiscal (sin deflactar: cocientes del mismo anio):
  dependencia  = TNA / RON, promedio 2021-2023
  dep. per capita = TNA per capita relativa a la nacional, promedio 2021-2023
  recorte      = -[log(TNA/RON) prom. 2024-25 - log(TNA/RON) prom. 2022-23]
  recorte capital = idem con la partida 5.8 (obra publica y otros gastos de capital)
Modelo: log(empleo)_pt = a_{p,trim} + d_t + b1 zAUH x post + b2 zFISCAL x post (2016T1-ultimo, sin 2020).
"""
import numpy as np
import pandas as pd
from comun import oede_trimestral, cobertura_auh, exposicion_eph, transferencias, poblacion, mco_fe, guardar

OE = oede_trimestral()
F = transferencias().merge(poblacion(), on=["prov", "anio"], how="left")
F = F[F.anio.between(2010, 2025)]
F["tna_ron"] = F.tna / F.ron
F["cap_ron"] = F.tna_capital / F.ron
F["tna_pc_rel"] = (F.tna / F.poblacion) / F.anio.map(F.groupby("anio").tna.sum() / F.groupby("anio").poblacion.sum())


def prom(col, a0, a1):
    return F[F.anio.between(a0, a1)].groupby("prov")[col].mean()


E = cobertura_auh().to_frame()
E["menores_hogares_informales"] = exposicion_eph()       # exposicion a la AUH previa (EPH 2022-23)
E["dependencia_tna_ron"] = prom("tna_ron", 2021, 2023)
E["dependencia_per_capita"] = prom("tna_pc_rel", 2021, 2023)
E["recorte_tna"] = -(np.log(prom("tna_ron", 2024, 2025)) - np.log(prom("tna_ron", 2022, 2023)))
E["recorte_capital"] = -(np.log(prom("cap_ron", 2024, 2025)) - np.log(prom("cap_ron", 2022, 2023)))
for c in list(E.columns):
    E["z_" + c] = (E[c] - E[c].mean()) / E[c].std()
nac = F.groupby("anio")[["tna", "ron"]].sum()
serie_nac = (100 * nac.tna / nac.ron).rename("tna_sobre_ron_pct").reset_index()
print("TNA / RON nacional (%):\n", serie_nac[serie_nac.anio >= 2016].round(1).to_string(index=False))
print("\nCorrelaciones:\n", E[[c for c in E.columns if not c.startswith("z_")]].corr().round(2).to_string())

P = OE[(OE.anio >= 2016) & (OE.anio != 2020)].merge(E, left_on="prov", right_index=True)
P["t"] = list(zip(P.anio, P.trim))
P["tlab"] = P.anio.astype(str) + "T" + P.trim.astype(str)
P["fe_estac"] = P.prov + "|q" + P.trim.astype(str)
P["post"] = (P.t >= (2024, 2)).astype(int)
P["ly"] = np.log(P.empleo)
P["ly_sc"] = np.log(P.empleo_sin_constr)
for c in ["cobertura_auh", "menores_hogares_informales", "dependencia_tna_ron", "dependencia_per_capita",
          "recorte_tna", "recorte_capital"]:
    P["post_x_" + c] = P.post * P["z_" + c]
P = P.merge(F[["prov", "anio", "tna_ron"]], on=["prov", "anio"], how="left")
P["log_tna_ron"] = np.log(P.tna_ron)
FE = ["fe_estac", "tlab"]
A = "post_x_cobertura_auh"
especs = [("(1) solo AUH", "ly", [A], P),
          ("(2) + dependencia TNA/RON", "ly", [A, "post_x_dependencia_tna_ron"], P),
          ("(3) + dependencia per capita", "ly", [A, "post_x_dependencia_per_capita"], P),
          ("(4) + recorte TNA", "ly", [A, "post_x_recorte_tna"], P),
          ("(5) + recorte capital", "ly", [A, "post_x_recorte_capital"], P),
          ("(6) + dependencia + recorte", "ly", [A, "post_x_dependencia_tna_ron", "post_x_recorte_tna"], P),
          ("(7) + TNA/RON anual (hasta 2025T4)", "ly", [A, "log_tna_ron"], P[P.anio <= 2025]),
          ("(8) sin construccion, solo AUH", "ly_sc", [A], P),
          ("(9) sin construccion, + dependencia + recorte", "ly_sc",
           [A, "post_x_dependencia_tna_ron", "post_x_recorte_tna"], P),
          ("(10) exposicion previa (EPH 2022-23), sola", "ly", ["post_x_menores_hogares_informales"], P),
          ("(11) exposicion previa + dependencia + recorte", "ly",
           ["post_x_menores_hogares_informales", "post_x_dependencia_tna_ron", "post_x_recorte_tna"], P)]
filas = []
for nombre, y, xs, d in especs:
    d = d.dropna(subset=[y] + xs)
    tab, n, G = mco_fe(d, y, xs, FE, xs)
    for _, r in tab.iterrows():
        filas.append([nombre, r.variable, r.coef, r.ee_cluster_prov, r.p_cluster, r.p_wild, n, G])
T = pd.DataFrame(filas, columns=["especificacion", "variable", "coef", "ee_cluster_prov", "p_cluster", "p_wild",
                                 "N", "provincias"])
print("\nCarrera de canales (log empleo por 1 DE)\n", T.round(4).to_string(index=False))

ev = []
for a in [a for a in sorted(P.anio.unique()) if a != 2023]:
    for e in ("cobertura_auh", "recorte_tna"):
        P["ev_%s_%d" % (e, a)] = P["z_" + e] * (P.anio == a)
        ev.append("ev_%s_%d" % (e, a))
tab, _, _ = mco_fe(P, "ly", ev, FE, ev, boot=False)
tab["exposicion"] = tab.variable.str.extract(r"ev_(.*)_\d{4}")[0]
tab["anio"] = tab.variable.str[-4:].astype(int)
EV = tab[["exposicion", "anio", "coef", "ee_cluster_prov", "p_cluster"]]
print("\nEvent study conjunto (ref. 2023)\n", EV.round(4).to_string(index=False))
guardar({"carrera_canales": T, "event_study": EV, "exposiciones": E.reset_index().rename(columns={"index": "prov"}),
         "tna_ron_nacional": serie_nac, "panel_fiscal": F}, "05_canal_fiscal")
print("\nListo: results/05_canal_fiscal.xlsx")
