# -*- coding: utf-8 -*-
"""La definicion de formalidad de Garganta y Gasparini aplicada a las bases del INDEC.

formal_gg (comun.py): asalariado con descuento jubilatorio (PP07H = 1) o cuentapropista con ingreso de la
ocupacion principal (P21) por encima del umbral deducido de la base de los autores (UMBRAL_CP).
Muestra como la de los autores: 18-70 anios, sin educacion superior, deciles 1-3, desocupados, informales o
trabajadores sin salario (sin patrones), en hogares sin miembros formales. Se compara con la definicion legal.
"""
import numpy as np, pandas as pd
from comun import cargar_eph
rows = []
for y in range(2005, 2011):
    for q in (1, 2):
        a = cargar_eph(y, q); b = cargar_eph(y + 1, q)
        a = a[a.CH06.between(18, 70) & a.NIVEL_ED.isin([1, 2, 3, 4, 7]) & a.DECCFR.between(1, 3)
              & (((a.ESTADO == 1) & (a.formal_gg == 0) & (a.CAT_OCUP != 1)) | (a.ESTADO == 2))
              & (a.hh_formal_gg == 0)]
        m = a.merge(b[["pid", "CH04", "CH06", "formal_gg", "formal"]], on="pid", suffixes=("", "_1"))
        m = m[(m.CH04 == m.CH04_1) & (m.CH06_1 - m.CH06).between(0, 2)].copy()
        m["anio"], m["q"] = y, q
        rows.append(m)
P = pd.concat(rows, ignore_index=True)
P["treat"] = (P.n_kids > 0).astype(int); P["post"] = (P.anio >= 2009).astype(int)
def did(d, y, w):
    X = np.column_stack([np.ones(len(d)), d.treat, d.post, d.treat * d.post])
    W = np.ones(len(d)) if w is None else d[w].values / d[w].mean(); s = np.sqrt(W)
    b = np.linalg.lstsq(X * s[:, None], d[y].values * s, rcond=None)[0]; return b[2], b[3]
for lab, d in (("una obs por persona", P.sort_values("q").drop_duplicates(["pid", "anio"])), ("T1 y T2 (semestral)", P)):
    for y in ("formal_gg_1", "formal_1"):
        for w in (None, "PONDERA"):
            po, dd = did(d, y, w)
            print("%-20s %-12s %-8s N %6d  Post %+.3f  DiD %+.4f" % (lab, y, w or "sin pond", len(d), po, dd))
d = P
t = d.groupby(["anio", "treat"]).apply(lambda g: 100 * np.average(g.formal_gg_1, weights=g.PONDERA)).unstack()
print(t.round(1))
