# -*- coding: utf-8 -*-
"""AUH con los censos: diferencia en diferencias por departamento y heterogeneidad con efectos fijos.

Datos: data/censo/hijos{2001,2010,2022}_dpto.csv (script 43a). Adultos de 18 a 64 anios.
Brecha de cada departamento y censo: tasa de empleo registrado (le descuentan o aporta) de quienes viven en
hogares con menores de 18 MENOS la de quienes viven en hogares sin menores. Su cambio entre censos es una
diferencia en diferencias dentro del departamento: lo comun a todo el departamento se cancela.
  2001 -> 2010: el censo de 2010 (oct-2010) llega 11 meses despues de la AUH (nov-2009).
  2010 -> 2022: AUH madura (con Tarjeta Alimentar desde 2020), antes de la duplicacion de 2024.
Resultados: registrados / ocupados y registrados / poblacion; variante sin educacion superior (2010 y 2022).

Heterogeneidad (cambio de la brecha 2010-2022 y 2001-2010 sobre caracteristicas del departamento, con efectos
fijos de provincia, ponderado por los adultos de 2010, errores por provincia, aleatorizacion dentro de
provincia; las de region van con efectos de region):
  - valor relativo de la AUH: AUH promedio de 2014 / salario registrado privado mediano del departamento (CEP XXI)
  - proporcion de ocupados en el comercio (2010)
  - informalidad inicial (1 - registrados/ocupados, 2010)
  - parte rural (censo 2022)
  - exposicion a PNC por invalidez (cambio 2010-2022, script 37b)
  - NEA y NOA (sin efectos fijos, porque es constante dentro de cada provincia y region; sin aleatorizacion)
"""
import os
import numpy as np
import pandas as pd
import comun
from comun import DATA, guardar, FIG, mco, REGION_PROV, series_auh

rng = np.random.default_rng(2026)
CEN = os.path.join(DATA, "censo")
PROV_COD = {2: "caba", 6: "buenos aires", 10: "catamarca", 14: "cordoba", 18: "corrientes", 22: "chaco", 26: "chubut",
            30: "entre rios", 34: "formosa", 38: "jujuy", 42: "la pampa", 46: "la rioja", 50: "mendoza", 54: "misiones",
            58: "neuquen", 62: "rio negro", 66: "salta", 70: "san juan", 74: "san luis", 78: "santa cruz",
            82: "santa fe", 86: "santiago del estero", 90: "tucuman", 94: "tierra del fuego"}


def tasas(anio, mujer=None):
    d = pd.read_csv(os.path.join(CEN, "hijos%d_dpto.csv" % anio))
    d = d[d.dpto > 0].copy()
    d["dpto"] = np.where(d.dpto // 1000 == 2, 2000, d.dpto)
    if mujer is not None:
        d = d[d.mujer == mujer]
    g = d.groupby(["dpto", "con_hijos"]).sum(numeric_only=True)
    t = pd.DataFrame({"fo": 100 * g.formal / g.ocup, "fp": 100 * g.formal / g.pob18_64,
                      "fo_ss": 100 * g.formal_ss / g.ocup_ss, "fp_ss": 100 * g.formal_ss / g.pob_ss,
                      "pob": g.pob18_64}).unstack("con_hijos")
    out = pd.DataFrame({v: t[(v, 1)] - t[(v, 0)] for v in ("fo", "fp", "fo_ss", "fp_ss")})
    out["pob"] = t[("pob", 0)] + t[("pob", 1)]
    tot = d.groupby("dpto").sum(numeric_only=True)
    out["formal_ocup"] = 100 * tot.formal / tot.ocup
    out["comercio"] = 100 * tot.ocup_comercio / tot.ocup
    return out


def armar(mujer=None):
    B = {a: tasas(a, mujer) for a in (2001, 2010, 2022)}
    P = pd.DataFrame(index=B[2010].index)
    for a, b in B.items():
        for v in ("fo", "fp", "fo_ss", "fp_ss"):
            P["%s_%d" % (v, a)] = b[v]
    P["pob"] = B[2010].pob
    P["informalidad_10"] = 100 - B[2010].formal_ocup
    P["comercio_10"] = B[2010].comercio
    P = P[P.pob > 1000]
    P["prov"] = (P.index // 1000).map(PROV_COD)
    P["region"] = P.prov.map(lambda p: "GBA" if p == "caba" else REGION_PROV.get(p))
    for v in ("fo", "fp", "fo_ss", "fp_ss"):
        P["d1_" + v] = P["%s_2010" % v] - P["%s_2001" % v]
        P["d2_" + v] = P["%s_2022" % v] - P["%s_2010" % v]
    return P


P = armar()
# MUESTRA_GBA: "todos" (por defecto), "sin" (sin CABA ni partidos del GBA) o "solo" (solo CABA y partidos del GBA)
MUESTRA_GBA = os.environ.get("MUESTRA_GBA", "todos")
_c = pd.read_csv(os.path.join(CEN, "censo2022_dpto_aglo.csv"))
_sh = _c.assign(g=_c.aglo == 1).groupby("dpto").apply(lambda z: z.pob[z.g].sum() / z.pob.sum())
GBA = [d for d in _sh[_sh > 0.5].index if d // 1000 == 6] + [2000]
if MUESTRA_GBA == "sin":
    P = P[~P.index.isin(GBA)]
elif MUESTRA_GBA == "solo":
    P = P[P.index.isin(GBA)]
SUF = "" if MUESTRA_GBA == "todos" else "_gba_" + MUESTRA_GBA
print("Muestra:", MUESTRA_GBA, "| CABA y partidos del GBA:", len(GBA))
# caracteristicas del departamento
A = series_auh()
AUH14 = A.loc["2014-01-01":"2014-12-01", "auh"].mean()
W = pd.read_csv(os.path.join(DATA, "cep", "w_median_depto_priv.csv"))
W = W[(W.fecha.str[:4] == "2014") & (W.w_median > 0) & W.codigo_departamento_indec.notna()]
W["dpto"] = np.where(W.codigo_departamento_indec // 1000 == 2, 2000, W.codigo_departamento_indec).astype(int)
P["auh_rel"] = AUH14 / W.groupby("dpto").w_median.mean()
c22 = pd.read_csv(os.path.join(CEN, "censo2022_dpto_aglo.csv"))
c22["dpto"] = np.where(c22.dpto // 1000 == 2, 2000, c22.dpto)
P["rural"] = 100 * c22[c22.urp == 2].groupby("dpto").pob.sum().reindex(P.index).fillna(0) / c22.groupby("dpto").pob.sum()
pn = {}
for a in (2010, 2022):
    c = pd.read_csv(os.path.join(CEN, "censo%d_dpto_aglo.csv" % a))
    c["dpto"] = np.where(c.dpto // 1000 == 2, 2000, c.dpto)
    g = c.groupby("dpto").sum(numeric_only=True)
    pn[a] = 100 * g.pnc_inv18_59 / g.pob18_59
P["d_pnc"] = pn[2022] - pn[2010]
P["nea_noa"] = P.region.isin(["NEA", "NOA"]).astype(int)
print("Departamentos:", len(P), "| AUH promedio 2014: $%.0f | AUH / salario local: mediana %.3f" % (AUH14, P.auh_rel.median()))

pd.set_option("display.width", 230)
# ---------------------------------------------------------------- diferencia en diferencias agregada
AG = []
for v, nom in (("fo", "registrados / ocupados"), ("fp", "registrados / poblacion"), ("fo_ss", "reg./ocupados, sin ed. superior"),
               ("fp_ss", "reg./poblacion, sin ed. superior")):
    row = [nom]
    for a in (2001, 2010, 2022):
        x = P["%s_%d" % (v, a)]
        ok = x.notna()
        row.append(np.average(x[ok], weights=P.pob[ok]))
    AG.append(row)
AG = pd.DataFrame(AG, columns=["resultado", "brecha_2001", "brecha_2010", "brecha_2022"])
AG["dif_2001_2010"] = AG.brecha_2010 - AG.brecha_2001
AG["dif_2010_2022"] = AG.brecha_2022 - AG.brecha_2010
print("\nBrecha de empleo registrado: con menores en el hogar MENOS sin menores (pp, promedio ponderado de departamentos)\n",
      AG.round(2).to_string(index=False))


# ---------------------------------------------------------------- heterogeneidad
def reg(w, y, xs, fe_col="prov", perm=None, nperm=499):
    w = w.dropna(subset=[y] + xs).copy()
    if fe_col is None:
        w["_unico"] = 0
        fe_col, perm = "_unico", None
    niv = sorted(w[fe_col].unique())
    fe = []
    for n in niv[1:]:
        c = "fe_" + str(n).replace(" ", "_")
        w[c] = (w[fe_col] == n).astype(int)
        fe.append(c)
    r, _, _ = mco(w, xs + fe, [], y=y, grupo="prov", peso="pob")
    pri = np.nan
    if perm:
        sims = []
        for _ in range(nperm):
            w2 = w.copy()
            w2[perm] = w.groupby(fe_col)[perm].transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
            sims.append(mco(w2, xs + fe, [], y=y, grupo="prov", peso="pob")[0][perm][0])
        pri = np.mean(np.abs(sims) >= abs(r[perm][0]) - 1e-12)
    return r, pri, len(w)


HET = [("auh_rel", "AUH / salario registrado local (+1 desvio)", "prov"),
       ("comercio_10", "ocupados en comercio 2010 (+1 desvio)", "prov"),
       ("informalidad_10", "informalidad 2010 (+1 desvio)", "prov"),
       ("rural", "poblacion rural (+1 desvio)", "prov"),
       ("d_pnc", "expansion de PNC por invalidez (+1 desvio)", "prov"),
       ("nea_noa", "NEA y NOA (sin efectos fijos: es constante dentro de provincia y region)", None)]
for h, _, _ in HET:
    if h != "nea_noa":
        P[h + "_z"] = (P[h] - np.average(P[h].dropna(), weights=P.pob[P[h].notna()])) / P[h].std()
    else:
        P[h + "_z"] = P[h]
FIL = []
for per in ("d2", "d1"):
    for v in ("fo", "fp", "fo_ss"):
        y = "%s_%s" % (per, v)
        if per == "d1" and v.endswith("_ss"):
            continue
        base = "%s_%s" % (v, 2010 if per == "d2" else 2001)
        for h, nom, fe in HET:
            r, pri, n = reg(P, y, [h + "_z", base], fe_col=fe, perm=h + "_z", nperm=299)
            FIL.append(["2010-2022" if per == "d2" else "2001-2010", v, nom, r[h + "_z"][0], r[h + "_z"][1],
                        r[h + "_z"][2], pri, n])
        print("  listo:", y)
R = pd.DataFrame(FIL, columns=["periodo", "resultado", "caracteristica", "efecto_sobre_cambio_brecha_pp", "ee",
                               "p_cluster", "p_RI", "N"])
print("\nHeterogeneidad: cambio de la brecha (con - sin menores) segun caracteristicas del departamento\n"
      "(negativo = la brecha se abre mas en contra de los hogares con menores donde la caracteristica es mayor)\n",
      R.round(3).to_string(index=False))

# todas juntas
J = []
for per, v in (("d2", "fo"), ("d2", "fp"), ("d1", "fo")):
    y = "%s_%s" % (per, v)
    base = "%s_%s" % (v, 2010 if per == "d2" else 2001)
    xs = [h + "_z" for h, _, _ in HET if h != "nea_noa"] + [base]
    r, _, n = reg(P, y, xs)
    for h, nom, _ in HET:
        if h != "nea_noa":
            J.append([y, nom, r[h + "_z"][0], r[h + "_z"][2], n])
J = pd.DataFrame(J, columns=["resultado", "caracteristica", "coef_pp", "p_cluster", "N"])
print("\nTodas las caracteristicas juntas (efectos de provincia)\n", J.round(3).to_string(index=False))

guardar({"brecha_agregada": AG, "heterogeneidad": R, "conjunta": J, "departamentos": P.reset_index()},
        "43b_auh_departamentos" + SUF)
print("\nListo")
