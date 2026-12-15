# -*- coding: utf-8 -*-
"""Comparacion de modelos para la inscripcion de los cuentapropistas (continuacion del script 30).

Mismos datos (cuentapropistas con ingreso y PP05I, 2024T1-2026T2), mismas variables armonizadas 2004-2026
(comun.features_inscripcion) y misma validacion externa: se deja afuera un trimestre por vez. Los
hiperparametros se eligen con validacion cruzada INTERNA agrupada por trimestre (3 grupos) dentro de cada
particion de entrenamiento (validacion cruzada anidada), para no evaluar con los datos que eligieron el modelo.

Modelos:
  M0     solo percentil de ingreso (regla actual)
  RIDGE  logit con penalizacion L2, variables categoricas en dummies, C elegido por CV interna
  LASSO  logit con penalizacion L1, C elegido por CV interna
  ENET   logit elastic net (L1 + L2) por descenso de gradiente estocastico, penalizacion y mezcla por CV interna
  BAG    bagging de arboles de decision (300 arboles, muestras bootstrap)
  RF     random forest (bagging + submuestreo de variables), hoja minima por CV interna
  ET     extra trees (cortes aleatorios)
  HGB    gradient boosting por histogramas (script 30), tasa de aprendizaje y hojas por CV interna
  MLP    red neuronal (2 capas ocultas), regularizacion por CV interna
  ENS    promedio de probabilidades de HGB, RF y RIDGE (ensamble)
Metricas: AUC ponderada, log-loss, Brier, acierto y sensibilidad despues de llenar el cupo provincial (s_calib)
y con el cupo igual a la tasa declarada; acierto en construccion y comercio.
El mejor modelo por AUC se reentrena con todos los datos (con sus hiperparametros elegidos por CV) y se guarda
en data/calib_ml/modelo.joblib si supera al HGB del script 30.
"""
import os
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier,
                              BaggingClassifier)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import comun
from comun import (cargar_eph, existe_eph, guardar, DATA, percentil_ponderado, features_inscripcion,
                   VARS_INSCRIPCION_CAT, VARS_INSCRIPCION_NUM)

VARS = VARS_INSCRIPCION_NUM + VARS_INSCRIPCION_CAT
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
for c in ("horas", "edad"):        # imputacion simple para los modelos que no aceptan faltantes
    D[c + "_f"] = D[c].fillna(D[c].median())
print("Cuentapropistas:", len(D), "| trimestres:", D.trim.nunique())

NUMF = ["pct", "horas_f", "edad_f"]
ohe = lambda: ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), VARS_INSCRIPCION_CAT),
                                 ("num", StandardScaler(), NUMF)])
ordc = lambda: ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                         encoded_missing_value=-1), VARS_INSCRIPCION_CAT),
                                  ("num", "passthrough", NUMF)])
ordc_hgb = lambda: ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                             encoded_missing_value=-1), VARS_INSCRIPCION_CAT),
                                      ("num", "passthrough", VARS_INSCRIPCION_NUM)])
NCAT = len(VARS_INSCRIPCION_CAT)

# (pipeline base, nombre del paso final, grilla de hiperparametros)
MODELOS = {
    "RIDGE": (Pipeline([("pre", ohe()), ("m", LogisticRegression(penalty="l2", max_iter=3000))]),
              {"m__C": [0.1, 1.0, 10.0]}),
    "LASSO": (Pipeline([("pre", ohe()), ("m", LogisticRegression(penalty="l1", solver="liblinear", max_iter=3000))]),
              {"m__C": [0.1, 1.0]}),
    "ENET": (Pipeline([("pre", ohe()), ("m", SGDClassifier(loss="log_loss", penalty="elasticnet", max_iter=50,
                                                           tol=1e-4, random_state=2026))]),
             {"m__alpha": [1e-5, 1e-4], "m__l1_ratio": [0.3, 0.7]}),
    "BAG": (Pipeline([("pre", ordc()), ("m", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=20),
                                                               n_estimators=200, n_jobs=2, random_state=2026))]),
            {}),
    "RF": (Pipeline([("pre", ordc()), ("m", RandomForestClassifier(n_estimators=250, max_features="sqrt", n_jobs=2,
                                                                   random_state=2026))]),
           {"m__min_samples_leaf": [10, 40]}),
    "ET": (Pipeline([("pre", ordc()), ("m", ExtraTreesClassifier(n_estimators=250, max_features="sqrt",
                                                                 min_samples_leaf=10, n_jobs=2, random_state=2026))]),
           {}),
    "HGB": (Pipeline([("pre", ordc_hgb()), ("m", HistGradientBoostingClassifier(
        max_iter=400, min_samples_leaf=40, l2_regularization=1.0, categorical_features=list(range(NCAT)),
        early_stopping=False, random_state=2026))]),
        {"m__learning_rate": [0.05, 0.1], "m__max_leaf_nodes": [15, 31]}),
    "MLP": (Pipeline([("pre", ohe()), ("m", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                                                          early_stopping=True, random_state=2026))]),
            {"m__alpha": [1e-3, 1e-1]}),
}
SIN_PESO = {"MLP"}   # MLPClassifier no acepta sample_weight


def ajustar(pipe, Z):
    kw = {} if pipe.steps[-1][1].__class__ is MLPClassifier else {"m__sample_weight": (Z.PONDERA / Z.PONDERA.mean()).to_numpy()}
    return pipe.fit(Z[VARS + ["horas_f", "edad_f"]], Z.declara, **kw)


def predecir(pipe, Z):
    return pipe.predict_proba(Z[VARS + ["horas_f", "edad_f"]])[:, 1]


def grilla(params):
    from itertools import product
    if not params:
        return [{}]
    k = list(params)
    return [dict(zip(k, v)) for v in product(*[params[i] for i in k])]


def elegir(nombre, Z):
    """CV interna agrupada por trimestre: devuelve los hiperparametros con mayor AUC media."""
    base, params = MODELOS[nombre]
    opciones = grilla(params)
    if len(opciones) == 1:
        return opciones[0]
    gkf = GroupKFold(n_splits=3)
    res = []
    for op in opciones:
        aucs = []
        for tr, va in gkf.split(Z, groups=Z.trim):
            p = ajustar(clone(base).set_params(**op), Z.iloc[tr])
            aucs.append(roc_auc_score(Z.declara.iloc[va], predecir(p, Z.iloc[va]), sample_weight=Z.PONDERA.iloc[va]))
        res.append(np.mean(aucs))
    return opciones[int(np.argmax(res))]


def llenar_cupo(te, score, cupo):
    f = np.zeros(len(te), dtype=int)
    te = te.assign(_s=score, _c=cupo, _i=np.arange(len(te)))
    for _, g in te.groupby("mercado"):
        g = g.sort_values("_s", ascending=False)
        cw = g.PONDERA.cumsum() / g.PONDERA.sum()
        k = int(np.searchsorted(cw.to_numpy(), g._c.iloc[0], side="right"))
        f[g._i.to_numpy()[:k]] = 1
    return f


# ---------------------------------------------------------------- validacion cruzada anidada
PRED = {"M0": D.pct.to_numpy().copy()}
ELEG, TIEMPO = {}, {}
CACHE = "/tmp/s31_cache"
os.makedirs(CACHE, exist_ok=True)
for nombre in MODELOS:
    fc_ = os.path.join(CACHE, nombre + ".joblib")
    if os.path.exists(fc_):
        PRED[nombre], ELEG[nombre], TIEMPO[nombre] = joblib.load(fc_)
        print("  %-6s (cache)" % nombre)
        continue
    t0 = time.time()
    PRED[nombre] = np.full(len(D), np.nan)
    ELEG[nombre] = []
    for t in sorted(D.trim.unique()):
        te = (D.trim == t).to_numpy()
        tr = D[~te].reset_index(drop=True)
        op = elegir(nombre, tr)
        ELEG[nombre].append(op)
        p = ajustar(clone(MODELOS[nombre][0]).set_params(**op), tr)
        PRED[nombre][te] = predecir(p, D[te])
    TIEMPO[nombre] = time.time() - t0
    joblib.dump((PRED[nombre], ELEG[nombre], TIEMPO[nombre]), fc_)
    print("  %-6s %.0f s  hiperparametros elegidos: %s" % (nombre, TIEMPO[nombre],
                                                           pd.Series([str(o) for o in ELEG[nombre]]).value_counts().index[0]))
PRED["ENS"] = (PRED["HGB"] + PRED["RF"] + PRED["RIDGE"]) / 3

D["s_decl"] = D.groupby(["trim", "mercado"]).apply(
    lambda g: pd.Series(np.average(g.declara, weights=g.PONDERA), index=g.index)).reset_index(level=[0, 1], drop=True)
w, yv = D.PONDERA.to_numpy(), D.declara.to_numpy()
RES = []
for m, sc in PRED.items():
    fc = np.zeros(len(D), dtype=int)
    fd = np.zeros(len(D), dtype=int)
    for t, g in D.groupby("trim"):
        ii = g.index.to_numpy()
        fc[ii] = llenar_cupo(g, sc[ii], g.s_calib.to_numpy())
        fd[ii] = llenar_cupo(g, sc[ii], g.s_decl.to_numpy())
    kc, kr = (D.rama == "construccion").to_numpy(), (D.rama == "comercio").to_numpy()
    prob = np.clip(sc, 1e-6, 1 - 1e-6) if m != "M0" else None
    RES.append([m, roc_auc_score(yv, sc, sample_weight=w),
                log_loss(yv, prob, sample_weight=w) if prob is not None else np.nan,
                brier_score_loss(yv, prob, sample_weight=w) if prob is not None else np.nan,
                100 * np.average(fc == yv, weights=w), 100 * np.average(fc[yv == 1], weights=w[yv == 1]),
                100 * np.average(fd == yv, weights=w),
                100 * np.average(fc[kc] == yv[kc], weights=w[kc]), 100 * np.average(fc[kr] == yv[kr], weights=w[kr]),
                TIEMPO.get(m, 0)])
RES = pd.DataFrame(RES, columns=["modelo", "AUC", "log_loss", "brier", "acierto_cupo_calib_%", "sensibilidad_%",
                                 "acierto_cupo_declarado_%", "acierto_construccion_%", "acierto_comercio_%",
                                 "segundos"]).sort_values("AUC", ascending=False)
pd.set_option("display.width", 230)
print("\nValidacion cruzada anidada (afuera: un trimestre por vez; adentro: 3 grupos de trimestres)\n",
      RES.round(4).to_string(index=False))

# intervalo por bootstrap de hogares-trimestre para la diferencia de AUC del mejor contra HGB
mejor = RES[~RES.modelo.isin(["M0"])].iloc[0].modelo
rng = np.random.default_rng(2026)
dif = []
for _ in range(200):
    i = rng.integers(0, len(D), len(D))
    dif.append(roc_auc_score(yv[i], PRED[mejor][i], sample_weight=w[i]) - roc_auc_score(yv[i], PRED["HGB"][i], sample_weight=w[i]))
print("\nMejor modelo: %s | diferencia de AUC contra HGB: %.4f (IC 95%% bootstrap %.4f a %.4f)"
      % (mejor, np.mean(dif), np.percentile(dif, 2.5), np.percentile(dif, 97.5)))

# ---------------------------------------------------------------- modelo final
if mejor != "HGB" and np.percentile(dif, 2.5) > 0 and mejor != "ENS":
    op = elegir(mejor, D)
    final = ajustar(clone(MODELOS[mejor][0]).set_params(**op), D)

    joblib.dump(comun.ModeloInscripcion(final, VARS + ["horas_f", "edad_f"], {c: D[c].median() for c in ("horas", "edad")}),
                os.path.join(DATA, "calib_ml", "modelo.joblib"))
    print("Se reemplaza data/calib_ml/modelo.joblib por %s %s" % (mejor, op))
else:
    print("Se mantiene el HGB del script 30 en data/calib_ml/modelo.joblib")

guardar({"validacion": RES, "hiperparametros": pd.DataFrame(
    [(m, str(o)) for m, l in ELEG.items() for o in l], columns=["modelo", "elegido_en_cada_particion"])},
    "31_inscripcion_modelos")
print("\nListo")
