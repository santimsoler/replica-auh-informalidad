# -*- coding: utf-8 -*-
"""Expansion de las PNC por invalidez y empleo registrado privado: diferencias en diferencias con
ventana movil.

Pregunta: las provincias donde mas aumento la cobertura de PNC, crecio menos el empleo registrado?

Tratamiento (PNC por invalidez cada 100 habitantes, BESS cuadro 3.6, poblacion fija de 2010):
  - grupos: las 6 provincias con mayor y las 6 con menor aumento de cobertura
      * "previo": aumento 2003-2008 (anterior al tramo de mayor expansion; no usa la politica evaluada)
      * "realizado": aumento 2008-2015
  - intensidad: aumento 2003-2008 estandarizado, las 24 provincias
Resultado: log del empleo asalariado registrado privado (OEDE/SIPA), trimestral, 2001T1-2016T4.
Con efectos fijos de provincia x trimestre del anio, el coeficiente es una diferencia de crecimiento
proporcional. Se reporta tambien la brecha de crecimiento de la poblacion entre grupos.

Para cada corte c (2003T1 a 2015T1) y ventana de w trimestres (8 y 12): se toman los w trimestres
anteriores y los w posteriores a c y se estima
    log y_pt = a_{p, trimestre del anio} + d_t + beta_c * T_p * 1[t >= c]
Inferencia: inferencia por aleatorizacion (grupos: las 924 formas de elegir 6 tratadas entre las 12;
intensidad: 999 permutaciones de la exposicion entre provincias) y errores agrupados por provincia.
Se reportan todos los cortes. Los cortes de 2003-2007 y de 2013-2015 funcionan como placebos.
Variante: control por exposicion a la AUH (cobertura x 1[t >= 2010T1]), que empezo en dic-2009.
"""
import itertools
import os
import numpy as np
import pandas as pd
from scipy import stats
from comun import (oede_trimestral, pnc_invalidez, poblacion, cobertura_auh, demean, _cr1, guardar, PROVS)

rng = np.random.default_rng(2026)
POB = poblacion()
pob10 = POB[POB.anio == 2010].set_index("prov").poblacion
PNC = pnc_invalidez().pivot(index="prov", columns="anio", values="pnc_inv")
pc = 100 * PNC.div(pob10, axis=0)
EXP = pd.DataFrame({"pnc_pc_2003": pc[2003], "pnc_pc_2008": pc[2008], "pnc_pc_2015": pc[2015],
                    "aumento_2003_2008": pc[2008] - pc[2003], "aumento_2008_2015": pc[2015] - pc[2008]})
EXP["anio_mayor_aumento"] = pc.diff(axis=1).loc[:, 2004:2016].idxmax(axis=1)
nac = PNC.sum()
SERIE = pd.DataFrame({"pnc_invalidez": nac, "variacion_pct": 100 * nac.pct_change(),
                      "aumento_absoluto": nac.diff()}).reset_index()

GRUPOS = {}
for crit, col in (("previo", "aumento_2003_2008"), ("realizado", "aumento_2008_2015")):
    o = EXP[col].sort_values()
    GRUPOS[crit] = (list(o.index[-6:]), list(o.index[:6]))
    EXP["grupo_" + crit] = np.where(EXP.index.isin(o.index[-6:]), "tratada",
                                    np.where(EXP.index.isin(o.index[:6]), "control", ""))
z_pre = (EXP.aumento_2003_2008 - EXP.aumento_2003_2008.mean()) / EXP.aumento_2003_2008.std()
cob = cobertura_auh()
z_auh = (cob - cob.mean()) / cob.std()
print("Correlacion aumento 2003-08 y 2008-15: %.2f | aumento 2003-08 y cobertura AUH: %.2f"
      % (EXP.aumento_2003_2008.corr(EXP.aumento_2008_2015), EXP.aumento_2003_2008.corr(cob)))
for crit, (t, c) in GRUPOS.items():
    print("Grupos %s -> tratadas: %s | control: %s" % (crit, ", ".join(t), ", ".join(c)))

OE = oede_trimestral()
P = OE[OE.anio.between(2001, 2016)].copy()
P["tq"] = P.anio * 4 + P.trim - 1                       # indice trimestral
P["ly"] = np.log(P.empleo)
P["fe_estac"] = P.prov + "|q" + P.trim.astype(str)
P["z_pre"] = P.prov.map(z_pre)
P["z_auh"] = P.prov.map(z_auh)
P = P.dropna(subset=["ly"])


def ols_cluster(y, X, g):
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    G = len(np.unique(g))
    se = np.sqrt(np.diag(_cr1(X, y - X @ b, g, XtX)))
    return b, se, 2 * stats.t.sf(np.abs(b / se), G - 1)


def ventana(c, w, provs=None):
    d = P[(P.tq >= c - w) & (P.tq < c + w)]
    if provs is not None:
        d = d[d.prov.isin(provs)]
    return d.reset_index(drop=True)


def corte(c, w, modo, crit=None, control_auh=False):
    """beta_c, ee, p (cluster) y p de aleatorizacion para un corte."""
    if modo == "grupos":
        trat, ctrl = GRUPOS[crit]
        d = ventana(c, w, trat + ctrl)
    else:
        d = ventana(c, w)
    post = (d.tq >= c).values.astype(float)
    fes = [d.fe_estac.values, d.tq.values]
    g = pd.factorize(d.prov)[0]
    provs = list(pd.unique(d.prov))
    extra = []
    if control_auh and 0 < (d.tq >= 2010 * 4).mean() < 1:    # solo si la AUH empieza dentro de la ventana
        extra = [d.z_auh.values * (d.tq >= 2010 * 4).values]
    elif control_auh:
        return None
    expo = (d.prov.isin(trat).values.astype(float) if modo == "grupos" else d.z_pre.values)
    M = demean(np.column_stack([d.ly.values, expo * post] + extra), fes)
    y, X = M[:, 0], M[:, 1:]
    if np.allclose(X[:, 0], 0):
        return None
    b, se, p = ols_cluster(y, X, g)
    # inferencia por aleatorizacion: se reasigna la exposicion entre provincias
    if modo == "grupos":
        asign = [set(s) for s in itertools.combinations(provs, 6)]
        valores = [d.prov.isin(s).values.astype(float) for s in asign]
    else:
        zp = d.drop_duplicates("prov").set_index("prov").z_pre
        valores = []
        for _ in range(999):
            perm = pd.Series(rng.permutation(zp.values), index=zp.index)
            valores.append(d.prov.map(perm).values)
    bs = []
    for v in valores:
        Mv = demean(np.column_stack([v * post] + extra), fes)
        Xv = np.column_stack([Mv[:, 0]] + ([X[:, 1]] if extra else []))
        bs.append(np.linalg.lstsq(Xv, y, rcond=None)[0][0])
    bs = np.array(bs)
    p_ri = np.mean(np.abs(bs) >= abs(b[0]) - 1e-12)
    return b[0], se[0], p[0], p_ri, len(d), len(provs)


filas = []
cortes = range(2003 * 4, 2015 * 4 + 1)
for w in (8, 12):
    for modo, crit, cauh in (("grupos", "previo", False), ("grupos", "realizado", False),
                             ("intensidad", None, False), ("intensidad", None, True)):
        for c in cortes:
            if c - w < 2001 * 4 or c + w > 2017 * 4:
                continue
            r = corte(c, w, modo, crit, cauh)
            if r is None:
                continue
            esp = ("6 vs 6, aumento " + ("2003-08" if crit == "previo" else "2008-15")) if modo == "grupos" else \
                ("intensidad (aumento 2003-08, 1 DE)" + (" + control AUH" if cauh else ""))
            filas.append([esp, w, c // 4, c % 4 + 1, "%dT%d" % (c // 4, c % 4 + 1), *r])
    print("ventana %d listo" % w)
R = pd.DataFrame(filas, columns=["especificacion", "ventana_trim", "anio", "trim", "corte", "beta", "ee_cluster",
                                 "p_cluster", "p_aleatorizacion", "N", "provincias"])
R["beta_pct"] = 100 * R.beta


def periodo(a):
    return "placebo previo (2003-2007)" if a <= 2007 else ("expansion (2008-2012)" if a <= 2012
                                                            else "placebo posterior (2013-2015)")


R["periodo"] = R.anio.map(periodo)
# resumen: cuantos cortes negativos y significativos (aleatorizacion, 10%) en cada tramo
S = (R.assign(neg_sig=(R.beta < 0) & (R.p_aleatorizacion < 0.10), pos_sig=(R.beta > 0) & (R.p_aleatorizacion < 0.10))
     .groupby(["especificacion", "ventana_trim", "periodo"])
     .agg(cortes=("beta", "size"), beta_medio_pct=("beta_pct", "mean"), beta_min_pct=("beta_pct", "min"),
          beta_max_pct=("beta_pct", "max"), negativos_sig_10=("neg_sig", "sum"), positivos_sig_10=("pos_sig", "sum"))
     .reset_index())
# brecha de crecimiento de la poblacion (proyecciones 2010-2015) entre tratadas y control
pg = POB.pivot(index="prov", columns="anio", values="poblacion")
crec = 100 * ((pg[2015] / pg[2010]) ** (1 / 5) - 1)
BR = pd.DataFrame([[crit, crec[t].mean(), crec[c].mean(), crec[t].mean() - crec[c].mean()]
                   for crit, (t, c) in GRUPOS.items()],
                  columns=["grupos", "crec_pob_anual_tratadas_pct", "crec_pob_anual_control_pct", "brecha_pp_anual"])
pd.set_option("display.width", 200)
print("\nSerie nacional de PNC por invalidez\n", SERIE.round(1).to_string(index=False))
print("\nResumen por tramo\n", S.round(3).to_string(index=False))
print("\nCrecimiento de la poblacion 2010-2015\n", BR.round(2).to_string(index=False))
guardar({"ventana_movil": R, "resumen": S, "exposicion": EXP.reset_index().rename(columns={"index": "prov"}),
         "serie_nacional_pnc": SERIE, "brecha_poblacion": BR}, "08_pnc_ventana_movil")
print("\nListo: results/08_pnc_ventana_movil.xlsx")
