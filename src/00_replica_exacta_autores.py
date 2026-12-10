# -*- coding: utf-8 -*-
"""Replica exacta de Garganta y Gasparini (2015) con la base de analisis y el do-file de los autores.

Datos: data/gg_jde/AUH_2005_2011.dta (base de los autores, armada con las bases semestrales armonizadas del
CEDLAS; tambien publicada en Mendeley Data, doi 10.17632/g393dywzgw.1, licencia CC BY-NC 3.0). No se incluye
en el repositorio.

1. Cuadro 3 del paper, con la especificacion del do-file (auh_informality.do): probit con ponderadores
   (pondera), errores agrupados por panel x region y efecto marginal de dprobit (cambio discreto evaluado en
   las medias ponderadas).
2. Por que no se reproducia con las bases del INDEC: se empareja cada persona de la base de los autores con
   la EPH del INDEC (CODUSU, NRO_HOGAR, edad y sexo) y se compara su condicion laboral (cond_a1, cond_a2:
   1 desocupado, 2 formal, 3 informal, 4 sin salario, 5 patron, 6 inactivo) con las variables de la EPH.
3. Descomposicion del efecto: pasar a ser asalariado registrado frente a pasar a ser cuentapropista
   clasificado como formal.
"""
import io
import os
import zipfile
import numpy as np
import pandas as pd
from scipy import stats, optimize
from comun import DATA, _archivo_eph, guardar

G = pd.read_stata(os.path.join(DATA, "gg_jde", "AUH_2005_2011.dta"), convert_categoricals=False)

# ---------------------------------------------------------------- 1. do-file de los autores
d = G.copy()
d["id"] = d.groupby(["codusu", "nro_hogar", "trimestre"]).ngroup()
d["flia_formal_a1"] = d.flia_formal.where(d.ano_p == 1).groupby(d.id).transform("max")
ini = d.cond_a1.isin([1, 3, 4]) & (d.flia_formal_a1 == 0)
d["dformal"] = np.where(ini, (d.cond_a2 == 2).astype(float), np.nan)
d["edad2"] = d.edad ** 2
d["pobre"] = (d.pipcf <= 30).astype(int)
d["after"] = d.panel.isin([5, 6]).astype(int)
d["after_hij"] = d.after * d.con_hijos
for r, v in enumerate(sorted(d.region.unique()), 1):
    d["reg_n%d" % r] = (d.region == v).astype(int)
for t in range(1, 7):
    d["t%d" % t] = (d.panel == t).astype(int)
    d["ch_%d" % t] = d.con_hijos * d["t%d" % t]
d["clu0"] = d.groupby(["panel", "region"]).ngroup()
S = d[(d.discapacitado == 0) & d.edad.between(18, 70) & (d.supc == 0) & (d.supi == 0) & (d.pobre == 1)
      & (d.ano_p == 1)]


def dprobit(df, xs, y="dformal", w="pondera", cl="clu0", var="after_hij"):
    df = df.dropna(subset=[y] + xs + [w])
    X = np.column_stack([df[xs].values.astype(float), np.ones(len(df))])
    yv, wv = df[y].values, df[w].values.astype(float)

    def nll(b):
        p = np.clip(stats.norm.cdf(X @ b), 1e-12, 1 - 1e-12)
        return -np.sum(wv * (yv * np.log(p) + (1 - yv) * np.log(1 - p)))

    def gr(b):
        xb = X @ b
        p = np.clip(stats.norm.cdf(xb), 1e-12, 1 - 1e-12)
        return -X.T @ (wv * stats.norm.pdf(xb) * (yv / p - (1 - yv) / (1 - p)))

    b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=gr, method="BFGS",
                          options={"gtol": 1e-9, "maxiter": 5000}).x
    xb = X @ b
    p = np.clip(stats.norm.cdf(xb), 1e-12, 1 - 1e-12)
    f = stats.norm.pdf(xb)
    sc = X * (wv * f * (yv / p - (1 - yv) / (1 - p)))[:, None]
    lam = f * (yv * f / p ** 2 + (1 - yv) * f / (1 - p) ** 2) + xb * f * (yv / p - (1 - yv) / (1 - p))
    Hi = np.linalg.inv((X * (wv * lam)[:, None]).T @ X)
    g = pd.factorize(df[cl])[0]
    Gc = g.max() + 1
    Sc = np.zeros((Gc, X.shape[1]))
    np.add.at(Sc, g, sc)
    N, K = X.shape
    V = Hi @ (Sc.T @ Sc) @ Hi * Gc / (Gc - 1) * (N - 1) / (N - K)
    j = xs.index(var)
    xm = np.average(X, axis=0, weights=wv)
    x1, x0 = xm.copy(), xm.copy()
    x1[j], x0[j] = 1, 0
    me = stats.norm.cdf(x1 @ b) - stats.norm.cdf(x0 @ b)
    grad = stats.norm.pdf(x1 @ b) * x1 - stats.norm.pdf(x0 @ b) * x0
    se = np.sqrt(grad @ V @ grad)
    return me, se, 2 * stats.norm.sf(abs(me / se)), len(df)


C1 = ["after_hij", "con_hijos", "after"]
BASE = ["edad", "edad2", "hombre", "pric", "seci", "secc", "jefe", "casado", "reg_n1", "reg_n2", "reg_n3", "reg_n4",
        "reg_n6", "hog_hijos"]
C2 = C1 + BASE + ["t2", "t3", "t4"]
C3 = C1 + BASE + ["sector", "t1", "t2", "t3", "t6", "ch_1", "ch_2", "ch_3", "ch_6"]
filas = []
for (nom, xs), (pp, npap) in zip((("(1) sin controles", C1), ("(2) con controles", C2),
                                  ("(3) con sector e interacciones por panel", C3)),
                                 ((-0.0765, 16635), (-0.0695, 16635), (-0.0821, 13777))):
    filas.append([nom, *dprobit(S, xs), pp, npap])
T3 = pd.DataFrame(filas, columns=["especificacion", "efecto_marginal", "ee", "p", "N", "paper", "N_paper"])
pd.set_option("display.width", 200)
print("CUADRO 3 con la base y la especificacion de los autores\n", T3.round(4).to_string(index=False))
S1 = S.dropna(subset=["dformal"])
TP = S1.groupby(["panel", "con_hijos"]).apply(lambda g: 100 * np.average(g.dformal, weights=g.pondera)).unstack()
TP.columns = ["sin_hijos_pct", "con_hijos_pct"]
TP = TP.reset_index()

# ---------------------------------------------------------------- 2. cruce con la EPH del INDEC
VARS = ["ESTADO", "CAT_OCUP", "PP07H", "PP07I", "P21", "PONDERA"]
cruce = []
G["CODUSU_"] = G.codusu.astype(str).str.strip()
for (a, t), g in G.groupby(["ano", "trimestre"]):
    z = zipfile.ZipFile(_archivo_eph(int(a), int(t)))
    for n in [x for x in z.namelist() if x.lower().endswith(".dta")]:
        e = pd.read_stata(io.BytesIO(z.read(n)), convert_categoricals=False)
        e.columns = [c.upper() for c in e.columns]
        if "CH04" in e.columns:
            break
    e["CODUSU_"] = e.CODUSU.astype(str).str.strip()
    e["hombre_e"] = (e.CH04 == 1).astype(int)
    k = ["CODUSU_", "NRO_HOGAR", "CH06", "hombre_e"]
    e = e.drop_duplicates(k, keep=False)
    cruce.append(g.merge(e[k + VARS], left_on=["CODUSU_", "nro_hogar", "edad", "hombre"], right_on=k, how="left"))
M = pd.concat(cruce, ignore_index=True)
M["cond"] = np.where(M.ano_p == 1, M.cond_a1, M.cond_a2)
print("\nPersonas de la base de los autores encontradas en la EPH del INDEC: %.1f%%" % (100 * M.ESTADO.notna().mean()))
oc = M[(M.ESTADO == 1) & (M.edad >= 18)]
CAT = pd.crosstab(oc.CAT_OCUP.map({1: "patron", 2: "cuenta propia", 3: "asalariado", 4: "sin salario"}),
                  oc.cond.map({2: "formal", 3: "informal", 4: "sin salario", 5: "patron", 0: "s/d"})).reset_index()
ASAL = pd.crosstab(oc[oc.CAT_OCUP == 3].PP07H.map({1: "con descuento jubilatorio", 2: "sin descuento"}),
                   oc[oc.CAT_OCUP == 3].cond.map({2: "formal", 3: "informal", 0: "s/d"})).reset_index()
print("\nCondicion de los autores segun categoria ocupacional de la EPH\n", CAT.to_string(index=False))
print("\nAsalariados: condicion de los autores segun descuento jubilatorio\n", ASAL.to_string(index=False))
# umbral de ingreso de los cuentapropistas clasificados como formales
um = []
for (a, t), g in oc[(oc.CAT_OCUP == 2) & oc.cond.isin([2, 3]) & (oc.P21 > 0)].groupby(["ano", "trimestre"]):
    f = g.cond == 2
    th, ac = max(((u, ((g.P21 > u) == f).mean()) for u in np.unique(g.P21)), key=lambda x: x[1])
    um.append([int(a), int(t), g[~f].P21.max(), th, ac, len(g)])
UM = pd.DataFrame(um, columns=["anio", "trimestre", "max_ingreso_informal", "umbral_que_mejor_separa",
                               "aciertos", "cuentapropistas"])
print("\nCuentapropistas: formal si el ingreso de la ocupacion principal (P21) supera un umbral\n",
      UM.round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. descomposicion del efecto
a1 = M[M.ano_p == 1].reset_index(drop=True)
a2 = M[M.ano_p == 2].reset_index(drop=True)
for x in (a1, a2):
    x["k"] = x.groupby(["codusu", "nro_hogar", "trimestre", "panel"]).cumcount()
P = a1.merge(a2[["codusu", "nro_hogar", "trimestre", "panel", "k", "edad", "hombre", "CAT_OCUP"]],
             on=["codusu", "nro_hogar", "trimestre", "panel", "k"], suffixes=("", "_2"))
P = P[(P.hombre == P.hombre_2) & (P.edad_2 - P.edad).between(0, 2)]
ff = a1.groupby(["codusu", "nro_hogar", "trimestre", "panel"]).flia_formal.max().rename("ff1")
P = P.join(ff, on=["codusu", "nro_hogar", "trimestre", "panel"])
s = P[(P.discapacitado == 0) & P.edad.between(18, 70) & (P.supc == 0) & (P.supi == 0) & (P.pipcf <= 30)
      & P.cond_a1.isin([1, 3, 4]) & (P.ff1 == 0)].copy()
s["after"] = s.panel.isin([5, 6]).astype(int)
s["dformal"] = (s.cond_a2 == 2).astype(int)
s["d_asal"] = ((s.cond_a2 == 2) & (s.CAT_OCUP_2 == 3)).astype(int)
s["d_cp"] = ((s.cond_a2 == 2) & (s.CAT_OCUP_2 == 2)).astype(int)
s["clu0"] = s.groupby(["panel", "region"]).ngroup()
X = np.column_stack([np.ones(len(s)), s.con_hijos, s.after, s.after * s.con_hijos])
sw = np.sqrt(s.pondera.values)
dc = []
for y, lab in (("dformal", "formal segun los autores (total)"), ("d_asal", "pasa a asalariado registrado"),
               ("d_cp", "pasa a cuentapropista clasificado como formal")):
    Xw, yw = X * sw[:, None], s[y].values * sw
    XtX = np.linalg.inv(Xw.T @ Xw)
    b = XtX @ Xw.T @ yw
    g = pd.factorize(s.clu0)[0]
    Sc = np.zeros((g.max() + 1, 4))
    np.add.at(Sc, g, Xw * (yw - Xw @ b)[:, None])
    Gc = g.max() + 1
    V = XtX @ (Sc.T @ Sc) @ XtX * Gc / (Gc - 1)
    dc.append([lab, b[2], b[3], np.sqrt(V[3, 3]), 2 * stats.t.sf(abs(b[3] / np.sqrt(V[3, 3])), Gc - 1), len(s)])
DC = pd.DataFrame(dc, columns=["resultado", "post_sin_hijos", "dif_en_dif_mco", "ee", "p", "N"])
TS = s.groupby(["panel", "con_hijos"]).apply(lambda g: pd.Series(
    {k: 100 * np.average(g[k], weights=g.pondera) for k in ("dformal", "d_asal", "d_cp")})).unstack().round(2)
TS.columns = ["%s_%s" % (a, "con_hijos" if b else "sin_hijos") for a, b in TS.columns]
TS = TS.reset_index()
print("\nDescomposicion (MCO ponderado, muestra emparejada con la EPH)\n", DC.round(4).to_string(index=False))
print("\nTasas ponderadas por panel (%)\n", TS.to_string(index=False))
guardar({"cuadro3": T3, "tasas_panel": TP, "condicion_vs_eph": CAT, "asalariados_vs_eph": ASAL,
         "umbral_cuentapropistas": UM, "descomposicion": DC, "tasas_descomposicion": TS}, "00_replica_exacta_autores")
print("\nListo: results/00_replica_exacta_autores.xlsx")
