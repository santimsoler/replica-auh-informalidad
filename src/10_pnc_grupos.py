# -*- coding: utf-8 -*-
"""PNC por invalidez: las 5 provincias con mas PNC frente a las de menos de 2 cada 100 habitantes.

Tratadas (mas de 5,9 PNC cada 100 hab. en 2024): Santiago del Estero, Chaco, Formosa, Misiones, Corrientes.
Control (las 5 con menos PNC, entre 0,6 y 1,5 cada 100 hab. en 2024): Tierra del Fuego, CABA, Santa Cruz,
Santa Fe y Chubut.

Poblacion: personas de 18 a 64 anios de los deciles 1-3 del ingreso per capita familiar, EPH continua,
1er y 2do trimestre, 2004-2025 (sin 2020; 2016 solo 2do trimestre). Resultados por provincia y anio (puntos):
  emp_formal (ocupados registrados / poblacion), informalidad (no registrados / ocupados), ocupados.

1. Series por grupo (promedio simple de provincias) y PNC cada 100 habitantes.
2. Event study: y_pt = a_p + d_t + sum_k b_k * T_p * 1[anio = k] (+ log VAB predicho), referencia 2004,
   el ultimo anio antes de la expansion. Inferencia por aleatorizacion: las 252 formas de elegir 5
   tratadas entre las 10 provincias.
3. Diferencias en diferencias por etapa (referencia 2004): expansion 2005-2015, meseta 2016-2019,
   reexpansion 2021-2025.
4. Mecanismo: si en las tratadas la PNC llego a personas que pueden trabajar, ahi los pensionados deberian
   trabajar mas en negro que en el control, donde serian sobre todo personas con discapacidad.
"""
import itertools
import numpy as np
import pandas as pd
from comun import cargar_eph, existe_eph, pnc_invalidez, poblacion, vab_cepal, demean, _cr1, guardar
from scipy import stats

TRAT = ["santiago del estero", "chaco", "formosa", "misiones", "corrientes"]
CTRL = ["tierra del fuego", "caba", "santa cruz", "santa fe", "chubut"]
PROVS10 = TRAT + CTRL
ANIOS = [a for a in range(2004, 2026) if a != 2020 and any(existe_eph(a, q) for q in (1, 2))]

# ---------------------------------------------------------------- EPH
ind = []
for y in ANIOS:
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        d = d[d.CH06.between(18, 64) & d.DECCFR.between(1, 3) & d.prov.isin(PROVS10)].copy()
        d["ocup"] = (d.ESTADO == 1).astype(float)
        d["emp_formal"] = ((d.ocup == 1) & (d.formal == 1)).astype(float)
        d["emp_informal"] = ((d.ocup == 1) & (d.formal == 0)).astype(float)
        d["pension"] = (d.V2_M > 0).astype(float)
        d["anio"] = y
        ind.append(d[["prov", "anio", "PONDERA", "ocup", "emp_formal", "emp_informal", "pension", "formal"]])
I = pd.concat(ind, ignore_index=True)
I["tratada"] = I.prov.isin(TRAT).astype(int)


def agregar(g):
    w = g.PONDERA
    oc = g[g.ocup == 1]
    return pd.Series({"emp_formal": 100 * np.average(g.emp_formal, weights=w),
                      "informalidad": 100 * np.average(oc.formal == 0, weights=oc.PONDERA),
                      "ocupados": 100 * np.average(g.ocup, weights=w),
                      "pension": 100 * np.average(g.pension, weights=w), "n": len(g)})


E = I.groupby(["prov", "anio"]).apply(agregar).reset_index()
pob = poblacion().pivot(index="prov", columns="anio", values="poblacion")
P = pnc_invalidez()
P["pnc100"] = [100 * v / pob.loc[p, max(a, 2010)] for p, a, v in zip(P.prov, P.anio, P.pnc_inv)]
V = vab_cepal()
nac = V.groupby(["rama", "anio"]).vab.sum()
V["nac_sin_p"] = V.set_index(["rama", "anio"]).index.map(nac).values - V.vab
b04 = V[V.anio == 2004].set_index(["prov", "rama"])
V["pred"] = (V.set_index(["prov", "rama"]).index.map(b04.vab).values * V.nac_sin_p /
             V.set_index(["prov", "rama"]).index.map(b04.nac_sin_p).values)
pred = np.log(V.groupby(["prov", "anio"]).pred.sum()).rename("l_vab_pred").reset_index()
E = E.merge(P[["prov", "anio", "pnc100"]], on=["prov", "anio"]).merge(pred, on=["prov", "anio"], how="left")
E["tratada"] = E.prov.isin(TRAT).astype(int)

# ---------------------------------------------------------------- 1. series por grupo
S = (E.assign(grupo=np.where(E.tratada == 1, "tratadas (5)", "control (5)"))
     .groupby(["grupo", "anio"])[["pnc100", "emp_formal", "informalidad", "ocupados", "pension"]].mean()
     .reset_index())
pd.set_option("display.width", 200)
print(S.pivot(index="anio", columns="grupo", values=["pnc100", "emp_formal", "informalidad"]).round(1).to_string())


# ---------------------------------------------------------------- 2 y 3. event study y DiD por etapa
def estimar(d, y, xcols, extra):
    fes = [d.prov.values, d.anio.values]
    M = demean(np.column_stack([d[y].values] + [d[c].values for c in xcols + extra]), fes)
    yt, X = M[:, 0], M[:, 1:]
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ yt
    g = pd.factorize(d.prov)[0]
    se = np.sqrt(np.diag(_cr1(X, yt - X @ b, g, XtX)))
    return b, se, yt, X


def ri(d, y, xcols_de, extra):
    """Coeficientes observados y p de aleatorizacion (252 asignaciones de 5 tratadas entre 10)."""
    xc = list(xcols_de(d.prov.isin(TRAT).values).keys())
    obs = pd.DataFrame(xcols_de(d.prov.isin(TRAT).values))
    dd = pd.concat([d.reset_index(drop=True), obs], axis=1)
    b, se, _, _ = estimar(dd, y, xc, extra)
    dist = []
    for s in itertools.combinations(PROVS10, 5):
        dp = pd.concat([d.reset_index(drop=True), pd.DataFrame(xcols_de(d.prov.isin(s).values))], axis=1)
        dist.append(estimar(dp, y, xc, extra)[0][:len(xc)])
    dist = np.array(dist)
    p = [(np.abs(dist[:, j]) >= abs(b[j]) - 1e-12).mean() for j in range(len(xc))]
    return xc, b[:len(xc)], se[:len(xc)], p


# Muestras: completa; sin 2021-2022 (salida de la pandemia, cuando las PNC no cambiaron); hasta 2019
# (expansion y meseta, sin pandemia).
MUESTRAS = (("completa", lambda d: d), ("sin 2021-2022", lambda d: d[~d.anio.isin([2021, 2022])]),
            ("hasta 2019", lambda d: d[d.anio <= 2019]))
filas_ev, filas_dd = [], []
for y in ("emp_formal", "informalidad"):
    for ctrl_lab, extra, d0 in (("EF provincia y anio", [], E[E.anio <= 2025]),
                                ("+ log VAB predicho", ["l_vab_pred"], E[E.anio <= 2024])):
        for mlab, filtro in MUESTRAS:
            d = filtro(d0).reset_index(drop=True)
            if mlab == "completa":
                anios_ev = [a for a in sorted(d.anio.unique()) if a != 2004]
                ev = lambda t, d=d, anios_ev=anios_ev: {"ev%d" % a: t * (d.anio.values == a) for a in anios_ev}
                xc, b, se, p = ri(d, y, ev, extra)
                for a, bb, ss, pp in zip(anios_ev, b, se, p):
                    filas_ev.append([y, ctrl_lab, a, bb, ss, pp])
            etapas = {"expansion_2005_2015": d.anio.between(2005, 2015).values,
                      "meseta_2016_2019": d.anio.between(2016, 2019).values}
            if (d.anio >= 2021).any():
                etapas["reexpansion_2021_2025"] = (d.anio >= 2021).values
            et = lambda t, etapas=etapas: {k: t * v for k, v in etapas.items()}
            xc, b, se, p = ri(d, y, et, extra)
            for nom, bb, ss, pp in zip(xc, b, se, p):
                filas_dd.append([y, ctrl_lab, mlab, nom, bb, ss, 2 * stats.t.sf(abs(bb / ss), 9), pp])
EV = pd.DataFrame(filas_ev, columns=["resultado_pp", "especificacion", "anio", "coef", "ee_cluster", "p_aleatorizacion"])
DD = pd.DataFrame(filas_dd, columns=["resultado_pp", "especificacion", "muestra", "etapa_vs_2004", "coef",
                                     "ee_cluster", "p_cluster", "p_aleatorizacion"])
print("\nDiferencias en diferencias por etapa (referencia 2004)\n", DD.round(3).to_string(index=False))
print("\nEvent study, empleo formal con VAB predicho\n",
      EV[(EV.resultado_pp == "emp_formal") & (EV.especificacion == "+ log VAB predicho")].round(3).to_string(index=False))

# ---------------------------------------------------------------- 4. mecanismo: pensionados que trabajan
I["etapa"] = np.select([I.anio <= 2015, I.anio <= 2019], ["2004-2015", "2016-2019"], "2021-2025")
mec = []
for (et, tr, pe), g in I.groupby(["etapa", "tratada", "pension"]):
    w = g.PONDERA
    mec.append([et, "tratadas" if tr else "control", "con pension" if pe else "sin pension",
                100 * np.average(g.ocup, weights=w), 100 * np.average(g.emp_formal, weights=w),
                100 * np.average(g.emp_informal, weights=w), len(g)])
MEC = pd.DataFrame(mec, columns=["etapa", "grupo", "pension", "ocupados_pct", "empleo_formal_pct",
                                 "empleo_informal_pct", "N"])
print("\nPensionados y no pensionados (bajos ingresos, 18-64)\n", MEC.round(1).to_string(index=False))
# diferencia en diferencias a nivel persona: pension x tratada, con EF provincia x anio y cluster provincia
I["pens_x_trat"] = I.pension * I.tratada
I["pa"] = I.prov + "_" + I.anio.astype(str)
mp = []
for y in ("emp_informal", "emp_formal", "ocup"):
    M = demean(np.column_stack([I[y].values, I.pension.values, I.pens_x_trat.values]), [I.pa.values])
    yt, X = M[:, 0], M[:, 1:]
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ yt
    se = np.sqrt(np.diag(_cr1(X, yt - X @ b, pd.factorize(I.prov)[0], XtX)))
    mp.append([y, 100 * b[0], 100 * se[0], 100 * b[1], 100 * se[1], 2 * stats.t.sf(abs(b[1] / se[1]), 9), len(I)])
MP = pd.DataFrame(mp, columns=["resultado", "pension_en_control_pp", "ee", "pension_x_tratada_pp", "ee_dif",
                               "p_dif", "N"])
print("\nPension x provincia tratada (EF provincia x anio)\n", MP.round(2).to_string(index=False))

guardar({"series": S, "event_study": EV, "did_etapas": DD, "mecanismo": MEC, "mecanismo_regresion": MP},
        "10_pnc_grupos")
print("\nListo: results/10_pnc_grupos.xlsx")
