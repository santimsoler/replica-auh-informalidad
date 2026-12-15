# -*- coding: utf-8 -*-
"""Modelo de inscripcion de los cuentapropistas con todas las variables disponibles (machine learning).

Objetivo: mejorar el orden con que se llena el cupo provincial de monotributistas de la definicion calibrada.
Se entrena con la EPH rediseniada (2024T1 en adelante; PP05I = 1 monotributo o 3 autonomo) y se aplica hacia
atras, por lo que solo se usan variables que existen y se codifican igual desde 2004 (comun.features_inscripcion):
percentil de ingreso dentro de la provincia y el trimestre, horas, edad, rama, aglomerado, lugar de trabajo
(PP04G, armonizado), tamanio del establecimiento (PP04C), local, maquinaria y vehiculo propios (PP05C_1-3),
PP05E, antiguedad (PP05H), ocupacion (CNO: caracter, jerarquia, tecnologia, calificacion), nivel educativo,
sexo, estado civil y lugar de nacimiento. Se excluyen hijos y composicion del hogar (son el tratamiento) y los
ingresos por subsidios.

Comparacion (validacion cruzada dejando afuera un trimestre por vez):
  M0  regla actual: solo el percentil de ingreso
  M1  logit: rama x percentil (script 29)
  M2  logit: rama x percentil + aglomerado
  M3  gradient boosting con todas las variables
Metricas: AUC ponderada y acierto/sensibilidad de la clasificacion despues de llenar el cupo provincial
(s_calib, como en la definicion) y con el cupo igual a la tasa declarada (aisla la calidad del orden).
El modelo final (M3 entrenado con todos los trimestres) se guarda en data/calib_ml/modelo.joblib y se usa con
FORMALIDAD=calib CALIB_ML=1.
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import comun
from comun import (cargar_eph, existe_eph, guardar, DATA, percentil_ponderado, features_inscripcion,
                   VARS_INSCRIPCION_CAT, VARS_INSCRIPCION_NUM)

TRIMS = [(y, q) for y in (2024, 2025, 2026) for q in (1, 2, 3, 4) if existe_eph(y, q)]
filas = []
for y, q in TRIMS:
    d = cargar_eph(y, q)
    cp = d[(d.ESTADO == 1) & (d.CAT_OCUP == 2) & d.PP05I.notna() & (d.P21 > 0)].copy()
    cp["mercado"] = cp.prov.replace({"caba": "buenos aires"})
    cp["pct"] = np.nan
    for mk, g in cp.groupby("mercado"):
        cp.loc[g.index, "pct"] = percentil_ponderado(g.P21.to_numpy(), g.PONDERA.to_numpy().astype(float))
    X = features_inscripcion(cp, cp.pct)
    X["declara"] = cp.PP05I.isin([1, 3]).astype(int)
    X["PONDERA"] = cp.PONDERA.astype(float)
    X["s_calib"] = cp.s_calib
    X["mercado"] = cp.mercado
    X["trim"] = "%dT%d" % (y, q)
    filas.append(X)
    del comun._cache[(y, q)]
D = pd.concat(filas, ignore_index=True)
print("Cuentapropistas con ingreso y PP05I:", len(D), "| trimestres:", D.trim.nunique(),
      "| inscriptos: %.1f%%" % (100 * np.average(D.declara, weights=D.PONDERA)))


def modelo(tipo):
    if tipo == "M1":
        cols = ["rama"]
    elif tipo == "M2":
        cols = ["rama", "AGLOMERADO"]
    if tipo in ("M1", "M2"):
        pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cols),
                                 ("num", StandardScaler(), ["pct"]),
                                 ("int", OneHotEncoder(handle_unknown="ignore"), ["rama"])], remainder="drop")
        return ("logit", pre, cols)
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                    encoded_missing_value=-1), VARS_INSCRIPCION_CAT),
                             ("num", "passthrough", VARS_INSCRIPCION_NUM)], remainder="drop")
    gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                        l2_regularization=1.0, categorical_features=list(range(len(VARS_INSCRIPCION_CAT))),
                                        early_stopping=False, random_state=2026)
    return Pipeline([("pre", pre), ("gb", gb)])


def ajustar_predecir(tipo, tr, te):
    if tipo == "M0":
        return te.pct.to_numpy()
    if tipo in ("M1", "M2"):
        # logit con constante y pendiente del percentil por rama (+ aglomerado en M2)
        def dis(Z, cats):
            out = [pd.get_dummies(Z.rama, prefix="r").astype(float)]
            out.append(out[0].mul(Z.pct, axis=0).add_prefix("x_"))
            if tipo == "M2":
                out.append(pd.get_dummies(Z.AGLOMERADO, prefix="a").astype(float))
            M = pd.concat(out, axis=1)
            return M.reindex(columns=cats, fill_value=0.0) if cats is not None else M
        Xtr = dis(tr, None)
        lr = LogisticRegression(C=100, max_iter=2000)
        lr.fit(Xtr, tr.declara, sample_weight=tr.PONDERA / tr.PONDERA.mean())
        return lr.predict_proba(dis(te, list(Xtr.columns)))[:, 1]
    m = modelo("M3")
    m.fit(tr[VARS_INSCRIPCION_NUM + VARS_INSCRIPCION_CAT], tr.declara, gb__sample_weight=tr.PONDERA / tr.PONDERA.mean())
    return m.predict_proba(te[VARS_INSCRIPCION_NUM + VARS_INSCRIPCION_CAT])[:, 1]


def llenar_cupo(te, score, cupo):
    """Marca formales a los de mayor score dentro de cada provincia hasta acumular la fraccion cupo."""
    f = np.zeros(len(te), dtype=int)
    te = te.assign(_s=score, _c=cupo, _i=np.arange(len(te)))
    for _, g in te.groupby("mercado"):
        g = g.sort_values("_s", ascending=False)
        cw = g.PONDERA.cumsum() / g.PONDERA.sum()
        k = int(np.searchsorted(cw.to_numpy(), g._c.iloc[0], side="right"))
        f[g._i.to_numpy()[:k]] = 1
    return f


PRED = {m: np.full(len(D), np.nan) for m in ("M0", "M1", "M2", "M3")}
for t in sorted(D.trim.unique()):
    te = D.trim == t
    for m in PRED:
        PRED[m][te.to_numpy()] = ajustar_predecir(m, D[~te], D[te])
    print("  validado", t)

# cupo declarado por provincia y trimestre (para aislar el orden)
D["s_decl"] = D.groupby(["trim", "mercado"]).apply(
    lambda g: pd.Series(np.average(g.declara, weights=g.PONDERA), index=g.index)).reset_index(level=[0, 1], drop=True)
RES, RAMA = [], []
for m, sc in PRED.items():
    fc = np.zeros(len(D), dtype=int)
    fd = np.zeros(len(D), dtype=int)
    for t, g in D.groupby("trim"):
        ii = g.index.to_numpy()
        fc[ii] = llenar_cupo(g, sc[ii], g.s_calib.to_numpy())
        fd[ii] = llenar_cupo(g, sc[ii], g.s_decl.to_numpy())
    w, yv = D.PONDERA.to_numpy(), D.declara.to_numpy()
    RES.append([m, roc_auc_score(yv, sc, sample_weight=w),
                100 * np.average(fc == yv, weights=w), 100 * np.average(fc[yv == 1], weights=w[yv == 1]),
                100 * np.average(fc, weights=w),
                100 * np.average(fd == yv, weights=w), 100 * np.average(fd[yv == 1], weights=w[yv == 1])])
    for r in ("comercio", "construccion", "servicios a empresas y financieros", "industria", "transporte"):
        k = (D.rama == r).to_numpy()
        RAMA.append([m, r, 100 * np.average(yv[k], weights=w[k]), 100 * np.average(fc[k], weights=w[k]),
                     100 * np.average(fc[k] == yv[k], weights=w[k]), roc_auc_score(yv[k], sc[k], sample_weight=w[k])])
RES = pd.DataFrame(RES, columns=["modelo", "AUC", "acierto_cupo_calib_%", "sensibilidad_cupo_calib_%",
                                 "formales_cupo_calib_%", "acierto_cupo_declarado_%", "sensibilidad_cupo_declarado_%"])
RAMA = pd.DataFrame(RAMA, columns=["modelo", "rama", "declara_%", "formal_cupo_calib_%", "acierto_%", "AUC"])
pd.set_option("display.width", 220)
print("\nValidacion fuera de muestra (un trimestre afuera por vez)\n", RES.round(3).to_string(index=False))
PV = RAMA.pivot(index="rama", columns="modelo", values=["formal_cupo_calib_%", "acierto_%"]).round(1)
PV.columns = ["%s_%s" % c for c in PV.columns]
PV.insert(0, "declara_%", RAMA.drop_duplicates("rama").set_index("rama")["declara_%"].round(1))
print("\nPor rama\n", PV.to_string())

# ---------------------------------------------------------------- importancia de variables (permutacion)
from sklearn.inspection import permutation_importance
m = modelo("M3")
Xa = D[VARS_INSCRIPCION_NUM + VARS_INSCRIPCION_CAT]
m.fit(Xa, D.declara, gb__sample_weight=D.PONDERA / D.PONDERA.mean())
pi = permutation_importance(m, Xa, D.declara, scoring="roc_auc", n_repeats=3, random_state=2026,
                            sample_weight=D.PONDERA.to_numpy())
IMP = pd.DataFrame({"variable": Xa.columns, "caida_AUC": pi.importances_mean}).sort_values("caida_AUC", ascending=False)
print("\nImportancia (caida de la AUC al permutar, en muestra)\n", IMP.round(4).to_string(index=False))

os.makedirs(os.path.join(DATA, "calib_ml"), exist_ok=True)
joblib.dump(m, os.path.join(DATA, "calib_ml", "modelo.joblib"))
guardar({"validacion": RES, "por_rama": RAMA, "importancia": IMP}, "30_inscripcion_ml")
print("\nListo")
