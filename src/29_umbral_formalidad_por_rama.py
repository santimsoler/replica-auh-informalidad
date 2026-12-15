# -*- coding: utf-8 -*-
"""El umbral de ingreso de la formalidad de los cuentapropistas es el mismo en todas las ramas?

La definicion calibrada asigna el cupo de monotributistas de cada provincia a los cuentapropistas de mayor P21,
sin distinguir rama. Si a igual ingreso un comerciante se inscribe mas que un trabajador de la construccion,
la regla subestima la formalidad del comercio y sobreestima la de la construccion, y eso puede contaminar la
comparacion entre ramas de los scripts 25-28.

Prueba con la EPH rediseniada (2024T1 en adelante), que pregunta a los independientes si estan inscriptos
(PP05I = 1 monotributo, 3 autonomo; 2 monotributo social, que no cuenta como formal para la AUH):
  1. Por rama: tasa declarada contra tasa calibrada, sensibilidad, y probabilidad de inscripcion por quintil
     de ingreso dentro de la provincia y el trimestre.
  2. Logit ponderado de la inscripcion sobre el percentil de P21 (dentro de provincia y trimestre) con
     constante y pendiente por rama: prueba de igualdad de comercio y construccion, y umbral implicito (el
     percentil en que la probabilidad llega a 50%).
  3. Regla corregida (CALIB_RAMA=1 en comun): el cupo provincial se llena por orden de la propension estimada
     en 2 (y no por P21 solo). Coeficientes en data/calib_rama/coeficientes.csv. Se valida en 2024-2026 y
     luego se reestiman los scripts 25 y 26 con FORMALIDAD=calib CALIB_RAMA=1.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import cargar_eph, existe_eph, guardar, DATA, percentil_ponderado

TRIMS = [(y, q) for y in (2024, 2025, 2026) for q in (1, 2, 3, 4) if existe_eph(y, q)]
MIN_N = 400


def cuentapropistas():
    out = []
    for y, q in TRIMS:
        d = cargar_eph(y, q)
        cp = d[(d.ESTADO == 1) & (d.CAT_OCUP == 2) & d.PP05I.notna() & (d.P21 > 0)].copy()
        cp["declara"] = cp.PP05I.isin([1, 3]).astype(int)
        cp["mercado"] = cp.prov.replace({"caba": "buenos aires"})
        cp["pct"] = np.nan
        for mk, g in cp.groupby("mercado"):
            cp.loc[g.index, "pct"] = percentil_ponderado(g.P21.to_numpy(), g.PONDERA.to_numpy().astype(float))
        cp["anio"], cp["trim"] = y, q
        out.append(cp[["anio", "trim", "prov", "rama", "P21", "pct", "declara", "formal_calib", "PONDERA",
                       "AGLOMERADO"]])
    for k in list(comun._cache):
        del comun._cache[k]
    return pd.concat(out, ignore_index=True)


def logit(X, y, w, cl, it=50):
    """Logit ponderado por IRLS con errores agrupados (sandwich)."""
    w = w / w.mean()
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b))
        W = w * p * (1 - p)
        H = X.T @ (X * W[:, None])
        b_new = b + np.linalg.solve(H, X.T @ (w * (y - p)))
        if np.max(np.abs(b_new - b)) < 1e-9:
            b = b_new
            break
        b = b_new
    p = 1 / (1 + np.exp(-X @ b))
    Hi = np.linalg.inv(X.T @ (X * (w * p * (1 - p))[:, None]))
    sc = X * (w * (y - p))[:, None]
    g = pd.factorize(cl)[0]
    S = np.zeros((g.max() + 1, X.shape[1]))
    np.add.at(S, g, sc)
    G = g.max() + 1
    V = Hi @ (S.T @ S) @ Hi * G / (G - 1)
    return b, V


# ---------------------------------------------------------------- 1. descriptivo por rama
CP = cuentapropistas()
CP["rama"] = CP.rama.fillna("otros")
cnt = CP.rama.value_counts()
CP["rama_m"] = np.where(CP.rama.map(cnt) >= MIN_N, CP.rama, "otros")
CP["quintil"] = np.minimum((CP.pct * 5).astype(int) + 1, 5)
pd.set_option("display.width", 230)


def resumen(g):
    w = g.PONDERA
    dec = g.declara == 1
    return pd.Series({"N": len(g), "declara_%": 100 * np.average(g.declara, weights=w),
                      "calibrada_%": 100 * np.average(g.formal_calib, weights=w),
                      "sensibilidad_%": 100 * np.average(g.formal_calib[dec], weights=w[dec]) if dec.any() else np.nan,
                      "acierto_%": 100 * np.average(g.formal_calib == g.declara, weights=w),
                      "percentil_ingreso_medio": np.average(g.pct, weights=w)})


R1 = CP.groupby("rama_m").apply(resumen).sort_values("declara_%", ascending=False)
print("1. Cuentapropistas 2024-2026: inscripcion declarada (PP05I) contra la regla calibrada, por rama\n",
      R1.round(1).to_string())
Q = (CP.groupby(["rama_m", "quintil"]).apply(lambda g: 100 * np.average(g.declara, weights=g.PONDERA))
     .unstack("quintil"))
print("\n   % inscripto por quintil de ingreso (dentro de provincia y trimestre)\n", Q.round(1).to_string())

# ---------------------------------------------------------------- 2. logit por rama
ramas = sorted(CP.rama_m.unique())
ref = "comercio"
X = [np.ones(len(CP)), CP.pct.to_numpy()]
nombres = ["const", "pct"]
for r in ramas:
    if r == ref:
        continue
    dr = (CP.rama_m == r).to_numpy().astype(float)
    X += [dr, dr * CP.pct.to_numpy()]
    nombres += ["d_" + r, "dxpct_" + r]
X = np.column_stack(X)
yv = CP.declara.to_numpy().astype(float)
wv = CP.PONDERA.to_numpy().astype(float)
cl = (CP.AGLOMERADO.astype(str) + "_" + CP.anio.astype(str)).to_numpy()
b, V = logit(X, yv, wv, cl)
B = pd.Series(b, index=nombres)
COEF = []
for r in ramas:
    a = B["const"] + (0 if r == ref else B["d_" + r])
    s = B["pct"] + (0 if r == ref else B["dxpct_" + r])
    COEF.append([r, a, s, -a / s if s > 0 else np.nan, 100 / (1 + np.exp(-(a + 0.5 * s)))])
COEF = pd.DataFrame(COEF, columns=["rama", "a", "b", "percentil_50pct", "prob_en_la_mediana_%"])
print("\n2. Logit: inscripto ~ a_rama + b_rama x percentil de ingreso\n", COEF.round(3).to_string(index=False))
# prueba conjunta: construccion igual a comercio (constante y pendiente)
if "construccion" in ramas:
    ii = [nombres.index("d_construccion"), nombres.index("dxpct_construccion")]
    th = b[ii]
    W = th @ np.linalg.inv(V[np.ix_(ii, ii)]) @ th
    G = len(np.unique(cl))
    p_cc = stats.f.sf(W / 2, 2, G - 1)
    # diferencia de probabilidad en la mediana de ingreso
    a_c, s_c = COEF.set_index("rama").loc["construccion", ["a", "b"]]
    a_m, s_m = COEF.set_index("rama").loc["comercio", ["a", "b"]]
    print("   Construccion = comercio (constante y pendiente): p = %.4f" % p_cc)
    print("   En la mediana de ingreso: comercio %.1f%%, construccion %.1f%%"
          % (100 / (1 + np.exp(-(a_m + 0.5 * s_m))), 100 / (1 + np.exp(-(a_c + 0.5 * s_c)))))
# prueba conjunta: todas las ramas iguales
ii = [i for i, n in enumerate(nombres) if n.startswith("d")]
W = b[ii] @ np.linalg.inv(V[np.ix_(ii, ii)]) @ b[ii]
print("   Todas las ramas iguales: p = %.4g" % stats.f.sf(W / len(ii), len(ii), len(np.unique(cl)) - 1))

os.makedirs(os.path.join(DATA, "calib_rama"), exist_ok=True)
COEF[["rama", "a", "b"]].to_csv(os.path.join(DATA, "calib_rama", "coeficientes.csv"), index=False)

# ---------------------------------------------------------------- 3. validacion de la regla corregida
os.environ["CALIB_RAMA"] = "1"
comun._MONO.pop("coef", None)
CP2 = cuentapropistas()
CP2["rama"] = CP2.rama.fillna("otros")
CP2["rama_m"] = np.where(CP2.rama.map(cnt).fillna(0) >= MIN_N, CP2.rama, "otros")
R3 = CP2.groupby("rama_m").apply(resumen)[["declara_%", "calibrada_%", "sensibilidad_%", "acierto_%"]]
R3.columns = [c + "_rama" for c in R3.columns]
CMP = R1[["declara_%", "calibrada_%", "acierto_%"]].join(R3[["calibrada_%_rama", "acierto_%_rama"]])
tot = pd.DataFrame({"declara_%": [100 * np.average(CP.declara, weights=CP.PONDERA)],
                    "calibrada_%": [100 * np.average(CP.formal_calib, weights=CP.PONDERA)],
                    "acierto_%": [100 * np.average(CP.formal_calib == CP.declara, weights=CP.PONDERA)],
                    "calibrada_%_rama": [100 * np.average(CP2.formal_calib, weights=CP2.PONDERA)],
                    "acierto_%_rama": [100 * np.average(CP2.formal_calib == CP2.declara, weights=CP2.PONDERA)]},
                   index=["TOTAL"])
CMP = pd.concat([CMP, tot])
print("\n3. Regla por P21 contra regla por propension de rama (2024-2026)\n", CMP.round(1).to_string())
os.environ["CALIB_RAMA"] = "0"

guardar({"por_rama": R1.reset_index(), "por_quintil": Q.reset_index(), "logit": COEF,
         "validacion": CMP.reset_index()}, "29_umbral_formalidad_por_rama")
print("\nListo")
