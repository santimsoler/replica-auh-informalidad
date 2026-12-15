# -*- coding: utf-8 -*-
"""PNC por departamento (censos): mecanismo y heterogeneidad del efecto sobre el empleo registrado.

1. Mecanismo. Si la PNC (incompatible con el empleo registrado hasta 2026) llega a personas que pueden trabajar,
   quienes la cobran deberian trabajar, y hacerlo en negro. Con los censos 2010 y 2022, personas de 18 a 59:
   tasa de ocupacion y proporcion de ocupados registrados de quienes cobran solo PNC, frente a quienes no cobran
   jubilacion ni pension, en el total, por region y segun la exposicion del departamento. Se descompone ademas
   cuanto de la caida del empleo registrado de cada departamento es "mecanica" (pensionados que trabajan en
   negro) y cuanto viene del resto de la poblacion.
2. Heterogeneidad de la diferencia larga 2010-2022 del script 37b (efectos de provincia, nivel inicial y
   tendencia 2001-2010 como controles; ponderado; errores por provincia; aleatorizacion dentro de provincia):
   interaccion del cambio de PNC con NEA y NOA, con el tamanio del departamento (debajo de 50.000 personas de
   18-64), con la formalidad inicial (debajo de la mediana) y con la parte rural.
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import DATA, guardar, FIG, REGION_PROV, mco

rng = np.random.default_rng(2026)
CEN = os.path.join(DATA, "censo")
PROV_COD = {2: "caba", 6: "buenos aires", 10: "catamarca", 14: "cordoba", 18: "corrientes", 22: "chaco", 26: "chubut",
            30: "entre rios", 34: "formosa", 38: "jujuy", 42: "la pampa", 46: "la rioja", 50: "mendoza", 54: "misiones",
            58: "neuquen", 62: "rio negro", 66: "salta", 70: "san juan", 74: "san luis", 78: "santa cruz",
            82: "santa fe", 86: "santiago del estero", 90: "tucuman", 94: "tierra del fuego"}
REG = lambda p: "GBA y CABA" if p == "caba" else REGION_PROV.get(p, "?")


def cargar(anio, por="dpto"):
    d = pd.read_csv(os.path.join(CEN, "censo%d_dpto_aglo.csv" % anio))
    d = d[d.dpto > 0].copy()
    d["dpto"] = np.where(d.dpto // 1000 == 2, 2000, d.dpto)
    d["rural"] = (d.urp == 2).astype(int)
    return d


# ---------------------------------------------------------------- 1. mecanismo
pd.set_option("display.width", 230)
MEC = []
for anio in (2010, 2022):
    d = cargar(anio)
    d["prov"] = (d.dpto // 1000).map(PROV_COD)
    d["region"] = d.prov.map(lambda p: "NEA y NOA" if REGION_PROV.get(p) in ("NEA", "NOA") else "resto")
    for nom, g in [("total", d)] + list(d.groupby("region")) + [("rural", d[d.urp == 2]), ("urbano", d[d.urp == 1])]:
        t = g.sum(numeric_only=True)
        MEC.append([anio, nom, 100 * t.pnc18_59 / t.pob18_59,
                    100 * t.pnc_ocup / t.pnc18_59, 100 * t.pnc_formal / t.pnc_ocup,
                    100 * t.nopen_ocup / t.nopen18_59, 100 * t.nopen_formal / t.nopen_ocup,
                    100 * (t.pnc_ocup - t.pnc_formal) / (t.ocup18_64 - t.formal18_64),
                    100 * t.pnc_m7_18_59 / t.pnc18_59, 100 * t.pnc_inv_ocup / t.pnc_inv18_59,
                    100 * t.pnc_inv_formal / t.pnc_inv_ocup])
MEC = pd.DataFrame(MEC, columns=["censo", "grupo", "cobra_solo_PNC_%", "PNC_ocupados_%", "PNC_ocupados_registrados_%",
                                 "sin_pension_ocupados_%", "sin_pension_ocupados_registrados_%",
                                 "pensionados_entre_ocupados_en_negro_%", "madres_7_hijos_entre_PNC_%",
                                 "PNC_sin_madres7_ocupados_%", "PNC_sin_madres7_ocupados_registrados_%"])
print("1. Situacion laboral de quienes cobran solo PNC (18-59) frente a quienes no cobran nada\n",
      MEC.round(1).to_string(index=False))

# por departamento: la expansion de PNC, aumenta los pensionados que trabajan en negro?
def dep(anio):
    d = cargar(anio).groupby("dpto").sum(numeric_only=True)
    return pd.DataFrame({"pnc": 100 * d.pnc18_59 / d.pob18_59,
                         "pnc_negro_pob": 100 * (d.pnc_ocup - d.pnc_formal) / d.pob18_59,
                         "nopen_formal_pob": 100 * d.nopen_formal / d.nopen18_59,
                         "formal_pob": 100 * d.formal18_64 / d.pob18_64, "formal_ocup": 100 * d.formal18_64 / d.ocup18_64,
                         "pob18_64": d.pob18_64, "rural_share": 0})


A, B = dep(2010), dep(2022)
P = A.join(B, lsuffix="_10", rsuffix="_22", how="inner")
P = P[P.pob18_64_10 > 500]
P["prov"] = (P.index // 1000).map(PROV_COD)
for v in ("pnc", "pnc_negro_pob", "nopen_formal_pob", "formal_pob", "formal_ocup"):
    P["d_" + v] = P[v + "_22"] - P[v + "_10"]
C01 = cargar(2001).groupby("dpto").sum(numeric_only=True)
P = P.join(pd.DataFrame({"formal_ocup_01": 100 * C01.formal18_64 / C01.ocup18_64,
                         "formal_pob_01": 100 * C01.formal18_64 / C01.pob18_64}), how="inner")
P["pre_formal_ocup"] = P.formal_ocup_10 - P.formal_ocup_01
P["pre_formal_pob"] = P.formal_pob_10 - P.formal_pob_01


def reg(w, y, xs, nperm=0, perm_var=None):
    w = w.dropna(subset=[y] + xs).copy()
    provs = sorted(w.prov.unique())
    fe = []
    for pr in provs[1:]:
        c = "pv_" + pr.replace(" ", "_")
        w[c] = (w.prov == pr).astype(int)
        fe.append(c)
    r, _, _ = mco(w, xs + fe, [], y=y, grupo="prov", peso="pob18_64_10")
    pri = {}
    if nperm:
        sims = []
        for _ in range(nperm):
            w2 = w.copy()
            sh = w.groupby("prov")["d_pnc"].transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
            for x in xs:
                if x == "d_pnc":
                    w2[x] = sh
                elif x.startswith("d_pnc_x_"):
                    w2[x] = sh * w2[x.replace("d_pnc_x_", "H_")]
            rr = mco(w2, xs + fe, [], y=y, grupo="prov", peso="pob18_64_10")[0]
            sims.append([rr[x][0] for x in xs if x.startswith("d_pnc")])
        sims = np.array(sims)
        for i, x in enumerate([x for x in xs if x.startswith("d_pnc")]):
            pri[x] = np.mean(np.abs(sims[:, i]) >= abs(r[x][0]) - 1e-12)
    return r, pri, len(w)


# descomposicion: cuanto del efecto sobre el empleo registrado/poblacion es mecanico
DES = []
for y, ctrl in (("d_formal_pob", ["formal_pob_10", "pre_formal_pob"]), ("d_pnc_negro_pob", ["pnc_negro_pob_10"]),
                ("d_nopen_formal_pob", ["nopen_formal_pob_10"])):
    r, pri, n = reg(P, y, ["d_pnc"] + ctrl, nperm=299)
    DES.append([y, r["d_pnc"][0], r["d_pnc"][1], r["d_pnc"][2], pri["d_pnc"], n])
DES = pd.DataFrame(DES, columns=["resultado", "beta_pp_por_pp_de_PNC", "ee", "p_cluster", "p_RI", "N"])
print("\n   Por departamento (2010-2022, dentro de provincia):\n"
      "   d_formal_pob = empleo registrado / poblacion 18-64; d_pnc_negro_pob = pensionados que trabajan en negro /"
      " poblacion 18-59; d_nopen_formal_pob = registrados / poblacion entre quienes NO cobran pension\n",
      DES.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. heterogeneidad
d22 = cargar(2022)
rur = d22.groupby("dpto").apply(lambda z: z.pob[z.urp == 2].sum() / z.pob.sum())
P["H_nea_noa"] = P.prov.map(lambda p: int(REGION_PROV.get(p) in ("NEA", "NOA")))
P["H_chico"] = (P.pob18_64_10 < 50000).astype(int)
P["H_informal"] = (P.formal_ocup_10 < P.formal_ocup_10.median()).astype(int)
P["H_rural"] = (P.index.map(rur) > 0.3).astype(int)
HET = []
for y, ctrl in (("d_formal_ocup", ["formal_ocup_10", "pre_formal_ocup"]), ("d_formal_pob", ["formal_pob_10", "pre_formal_pob"])):
    for h, nom in (("nea_noa", "NEA y NOA"), ("chico", "menos de 50.000 personas de 18-64"),
                   ("informal", "formalidad 2010 bajo la mediana"), ("rural", "mas de 30% rural")):
        w = P.copy()
        w["d_pnc_x_" + h] = w.d_pnc * w["H_" + h]
        r, pri, n = reg(w, y, ["d_pnc", "d_pnc_x_" + h] + ctrl, nperm=199)
        b0, b1 = r["d_pnc"][0], r["d_pnc_x_" + h][0]
        HET.append([y, nom, int(w["H_" + h].sum()), b0, r["d_pnc"][2], b0 + b1, b1, r["d_pnc_x_" + h][2], pri["d_pnc_x_" + h]])
    print("  listo heterogeneidad:", y)
HET = pd.DataFrame(HET, columns=["resultado", "grupo H", "departamentos_H", "efecto_resto", "p_resto", "efecto_H",
                                 "diferencia", "p_dif_cluster", "p_dif_RI"])
print("\n2. Heterogeneidad (pp de empleo registrado por pp de PNC; controles: nivel 2010 y cambio 2001-2010)\n",
      HET.round(3).to_string(index=False))

guardar({"mecanismo": MEC, "descomposicion": DES, "heterogeneidad": HET}, "39_pnc_mecanismo_heterogeneidad")
print("\nListo")
