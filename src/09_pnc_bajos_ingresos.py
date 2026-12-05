# -*- coding: utf-8 -*-
"""PNC por invalidez y empleo formal de la poblacion de bajos ingresos (la elegible para una PNC).

Hipotesis (efecto stock): en cada provincia y anio, mas PNC por habitante reduce el empleo formal de la
poblacion de bajos ingresos en edad de trabajar, porque quien cobra una PNC no puede tener un empleo
registrado. Debe verse durante la expansion (2004-2015), no durante la meseta (2016-2020) y de nuevo en
la reexpansion (2021-2023).

Poblacion: personas de 18 a 64 anios de los deciles 1-3 del ingreso per capita familiar (DECCFR), EPH
continua, 1er y 2do trimestre de cada anio (PONDERA); 2004-2025 sin 2020, 2016 solo 2do trimestre. Resultados por provincia y anio (en puntos):
  emp_formal    ocupados registrados / poblacion (PP07H = 1 o PP07I = 1)
  ocupados      ocupados / poblacion
  informalidad  ocupados no registrados / ocupados
  pension       con ingreso por jubilacion o pension (V2_M > 0) / poblacion: aproxima la cobertura de PNC
Exposicion: PNC por invalidez cada 100 habitantes (BESS cuadro 3.6, poblacion fija de 2010).
Controles de coyuntura (CEPAL, VAB provincial a precios de 2004, 52 ramas, 2004-2024):
  log VAB total; log VAB predicho (shift-share: estructura de 2004 x crecimiento nacional de cada rama
  sin la provincia); log VAB de sectores exogenos a la oferta local de trabajo (agro, pesca, mineria y
  petroleo); efectos fijos de region x anio; tendencias provinciales.
Errores agrupados por provincia y wild cluster bootstrap. Prueba de causalidad inversa (PNC de t+1),
estimaciones sacando una provincia por vez y por subperiodo.
Mecanismo (nivel persona): empleo formal de quienes cobran jubilacion o pension frente a quienes no,
dentro de la misma provincia y anio. Es descriptivo: una discapacidad tambien reduce el empleo.
"""
import numpy as np
import pandas as pd
from comun import (cargar_eph, existe_eph, pnc_invalidez, poblacion, vab_cepal, mco_fe, guardar, PROVS,
                   REGION_PROV)

# ---------------------------------------------------------------- EPH: poblacion de bajos ingresos
ANIOS = [a for a in range(2003, 2026) if a != 2020 and any(existe_eph(a, q) for q in (1, 2))]
fil, ind = [], []
for y in ANIOS:
    for q in (1, 2):
        if not existe_eph(y, q):
            continue
        d = cargar_eph(y, q)
        d = d[d.CH06.between(18, 64) & d.DECCFR.between(1, 3) & d.prov.notna()].copy()
        d["ocup"] = (d.ESTADO == 1).astype(float)
        d["emp_formal"] = (d.ocup == 1) & (d.formal == 1)
        d["pension"] = (d.V2_M > 0).astype(float)
        d["anio"], d["trim"] = y, q
        ind.append(d[["prov", "anio", "trim", "PONDERA", "CH04", "CH06", "ocup", "emp_formal", "pension",
                      "formal"]])
I = pd.concat(ind, ignore_index=True)
I["emp_formal"] = I.emp_formal.astype(float)


def agregar(g):
    w = g.PONDERA
    oc = g[g.ocup == 1]
    return pd.Series({"emp_formal": 100 * np.average(g.emp_formal, weights=w),
                      "ocupados": 100 * np.average(g.ocup, weights=w),
                      "informalidad": 100 * np.average(oc.formal == 0, weights=oc.PONDERA) if len(oc) else np.nan,
                      "pension": 100 * np.average(g.pension, weights=w), "n_eph": len(g)})


E = I.groupby(["prov", "anio"]).apply(agregar).reset_index()
print("Anios con EPH:", ANIOS, "| observaciones:", len(I))

# ---------------------------------------------------------------- PNC y VAB
pob10 = poblacion().query("anio == 2010").set_index("prov").poblacion
P = pnc_invalidez()
P["pnc100"] = 100 * P.pnc_inv / P.prov.map(pob10)
V = vab_cepal()
EXOG = ("Agricultura", "Pesca", "Extracción de carbón", "Extracción de minerales")
V["exog"] = V.rama.str.startswith(EXOG)
tot = V.groupby(["prov", "anio"]).vab.sum().rename("vab")
exo = V[V.exog].groupby(["prov", "anio"]).vab.sum().rename("vab_exog")
# shift-share: VAB de cada rama en 2004 x crecimiento nacional de la rama sin la provincia
nac = V.groupby(["rama", "anio"]).vab.sum()
V["nac_sin_p"] = V.set_index(["rama", "anio"]).index.map(nac).values - V.vab
base = V[V.anio == 2004].set_index(["prov", "rama"])
V["vab04"] = V.set_index(["prov", "rama"]).index.map(base.vab).values
V["nac04"] = V.set_index(["prov", "rama"]).index.map(base.nac_sin_p).values
V["pred"] = V.vab04 * V.nac_sin_p / V.nac04.replace(0, np.nan)
pred = V.groupby(["prov", "anio"]).pred.sum().rename("vab_pred")
CT = pd.concat([tot, exo, pred], axis=1).reset_index()

D = (E.merge(P[["prov", "anio", "pnc100"]], on=["prov", "anio"])
     .merge(CT, on=["prov", "anio"], how="left"))
D = D.sort_values(["prov", "anio"])
D["pnc100_lead"] = D.prov.map(lambda p: None)
pl = P.set_index(["prov", "anio"]).pnc100
D["pnc100_lead"] = [pl.get((p, a + 1), np.nan) for p, a in zip(D.prov, D.anio)]
D["l_vab"], D["l_vab_pred"], D["l_vab_exog"] = np.log(D.vab), np.log(D.vab_pred), np.log(D.vab_exog + 1)
D["region_anio"] = D.prov.map(REGION_PROV) + "_" + D.anio.astype(str)
D["fe_anio"] = D.anio.astype(str)
D["tend"] = D.anio - 2004
TR = []
for pr in PROVS[1:]:
    D["tr_" + pr] = (D.prov == pr) * D.tend
    TR.append("tr_" + pr)
DV = D.dropna(subset=["l_vab", "l_vab_pred"]).copy()          # anios con VAB (2004-2024)
print("Panel: %d provincia-anios, %d provincias, anios %s" % (len(DV), DV.prov.nunique(), sorted(DV.anio.unique())))

ESPECS = [("EF provincia y anio", [], ["prov", "fe_anio"]),
          ("+ log VAB total", ["l_vab"], ["prov", "fe_anio"]),
          ("+ log VAB predicho (shift-share)", ["l_vab_pred"], ["prov", "fe_anio"]),
          ("+ log VAB sectores exogenos", ["l_vab_exog"], ["prov", "fe_anio"]),
          ("+ VAB predicho + region x anio", ["l_vab_pred"], ["prov", "region_anio"]),
          ("+ VAB predicho + tendencias provinciales", ["l_vab_pred"] + TR, ["prov", "fe_anio"])]
filas = []
for yv in ("emp_formal", "ocupados", "informalidad", "pension"):
    for nombre, ctrl, fes in ESPECS:
        for pw, plab in ((None, "sin ponderar"), ("n_eph", "ponderado por casos EPH")):
            if yv != "emp_formal" and pw is not None:
                continue
            tab, n, G = mco_fe(DV, yv, ["pnc100"] + ctrl, fes, ["pnc100"], peso=pw)
            filas.append([yv, nombre, plab, *tab.iloc[0, 1:].tolist(), n, G])
T = pd.DataFrame(filas, columns=["resultado_pp", "especificacion", "ponderacion", "coef_por_pnc_cada_100hab",
                                 "ee_cluster_prov", "p_cluster", "p_wild", "N", "provincias"])
sd = DV.pnc100.std()
T["efecto_1DE_pp"] = T.coef_por_pnc_cada_100hab * sd
pd.set_option("display.width", 220)
print("\nPNC por invalidez (cada 100 hab.) y la poblacion de bajos ingresos 18-64\n", T.round(3).to_string(index=False))

# causalidad inversa, subperiodos y sacando una provincia por vez (especificacion con VAB predicho)
ot = []
Dl = DV.dropna(subset=["pnc100_lead"])
tab, n, G = mco_fe(Dl, "emp_formal", ["pnc100", "pnc100_lead", "l_vab_pred"], ["prov", "fe_anio"],
                   ["pnc100", "pnc100_lead"])
for _, r in tab.iterrows():
    ot.append(["contemporanea y adelantada", r.variable, *r.iloc[1:].tolist(), n, G])
for lab, (a0, a1) in (("expansion (2004-2015)", (2004, 2015)), ("meseta (2016-2019)", (2016, 2019)),
                      ("reexpansion (2019-2024)", (2019, 2025)), ("meseta y reexpansion (2016-2024)", (2016, 2025))):
    d = DV[DV.anio.between(a0, a1)]
    if d.anio.nunique() >= 3:
        tab, n, G = mco_fe(d, "emp_formal", ["pnc100", "l_vab_pred"], ["prov", "fe_anio"], ["pnc100"])
        ot.append([lab, "pnc100", *tab.iloc[0, 1:].tolist(), n, G])
# diferencias largas (corte transversal de 24 provincias): cambio del empleo formal entre dos anios sobre el
# cambio de PNC cada 100 hab., controlando por el cambio del log VAB predicho; errores robustos (HC1)
for a0, a1, lab in ((2004, 2015, "diferencia larga 2004-2015 (expansion)"),
                    (2015, 2019, "diferencia larga 2015-2019 (meseta)"),
                    (2019, 2024, "diferencia larga 2019-2024 (reexpansion)")):
    w0, w1 = DV[DV.anio == a0].set_index("prov"), DV[DV.anio == a1].set_index("prov")
    c = w1.index.intersection(w0.index)
    dy = (w1.emp_formal - w0.emp_formal)[c]
    X = np.column_stack([np.ones(len(c)), (w1.pnc100 - w0.pnc100)[c], (w1.l_vab_pred - w0.l_vab_pred)[c]])
    b = np.linalg.lstsq(X, dy.values, rcond=None)[0]
    u = dy.values - X @ b
    XtX = np.linalg.inv(X.T @ X)
    Vb = XtX @ (X.T * u ** 2) @ X @ XtX * len(c) / (len(c) - 3)
    ee = np.sqrt(Vb[1, 1])
    from scipy import stats as _st
    ot.append([lab, "cambio pnc100", b[1], ee, 2 * _st.t.sf(abs(b[1] / ee), len(c) - 3), np.nan, len(c), len(c)])
for pr in PROVS:
    tab, n, G = mco_fe(DV[DV.prov != pr], "emp_formal", ["pnc100", "l_vab_pred"], ["prov", "fe_anio"],
                       ["pnc100"], boot=False)
    ot.append(["sin " + pr, "pnc100", *tab.iloc[0, 1:].tolist(), n, G])
OT = pd.DataFrame(ot, columns=["chequeo", "variable", "coef", "ee_cluster_prov", "p_cluster", "p_wild", "N",
                               "provincias"])
print("\nChequeos (empleo formal, con VAB predicho)\n", OT.round(3).to_string(index=False))

# ---------------------------------------------------------------- mecanismo, nivel persona
I["edad2"] = I.CH06 ** 2
I["mujer"] = (I.CH04 == 2).astype(float)
I["prov_anio"] = I.prov + "_" + I.anio.astype(str)
mec = []
for periodo, d in (("todos los anios", I), ("2004-2014", I[I.anio.between(2004, 2014)]),
                   ("2017-2025", I[I.anio >= 2017])):
    tab, _, _ = mco_fe(d.reset_index(drop=True), "emp_formal", ["pension", "CH06", "edad2", "mujer"],
                       ["prov_anio"], ["pension"], boot=False)          # EF provincia x anio, cluster provincia
    tasa = d.groupby("pension").apply(lambda g: 100 * np.average(g.emp_formal, weights=g.PONDERA))
    mec.append([periodo, tasa.get(0.0), tasa.get(1.0), 100 * tab.coef[0], 100 * tab.ee_cluster_prov[0], len(d)])
MEC = pd.DataFrame(mec, columns=["periodo", "emp_formal_sin_pension_pct", "emp_formal_con_pension_pct",
                                 "diferencia_condicional_pp", "ee_pp", "N"])
print("\nEmpleo formal de quienes cobran jubilacion o pension (bajos ingresos, 18-64)\n", MEC.round(2).to_string(index=False))

guardar({"panel_pnc_bajos_ingresos": T, "chequeos": OT, "mecanismo_persona": MEC,
         "datos_provincia_anio": DV.drop(columns=TR)}, "09_pnc_bajos_ingresos")
print("\nListo: results/09_pnc_bajos_ingresos.xlsx")
