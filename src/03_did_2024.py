# -*- coding: utf-8 -*-
"""Diferencias en diferencias de Garganta y Gasparini aplicado a la duplicacion de la AUH (2024).

La duplicacion rige desde el 2/1/2024; por el rezago de pago, el primer cobro con monto duplicado
es de marzo de 2024.

A. Version estricta (identica al diseno del paper): paneles anuales del primer semestre, una
   observacion por persona. Pre: 2019-20, 2021-22, 2022-23 (los paneles con 1ra observacion en 2020
   se excluyen por el quiebre de la pandemia). Post: 2024-25 y 2025-26. El panel 2023-24 es de
   transicion (2da observacion en enero-junio de 2024): se excluye en la especificacion principal y
   se lo clasifica como pre o post como robustez.
B. Version ampliada: paneles trimestrales (T1 a T4) clasificados segun la fecha de la 2da
   observacion respecto de marzo de 2024; event study panel por panel.
C. Heterogeneidad provincial (triple diferencia): el efecto treat x post se interactua con la
   cobertura de AUH de la provincia (o su ingreso relativo), con efectos fijos provincia x panel.
"""
import numpy as np
import pandas as pd
from comun import (panel_eph, panel_anual_primer_semestre, existe_eph, mco, probit, wald,
                   cobertura_auh, ingreso_relativo_eph, guardar)

BASE = ["treat", "post", "treat_x_post"]
CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids", "hh_pension"]
FE2 = ["NIVEL_ED", "REGION", "panel"]
FE3 = FE2 + ["sector", "PP04C"]


def did(D, etiqueta):
    """Especificaciones (1)-(3) del paper + probit + salida a inactividad."""
    S = D[D.unemp == 0]
    filas = []
    for nombre, d, cont, dums in (("(1) sin controles", D, BASE, []),
                                  ("(2) controles + EF panel y region", D, BASE + CTRL, FE2),
                                  ("(3) sin desocupados + sector y tamanio", S, BASE + CTRL, FE3)):
        r, _, _ = mco(d, cont, dums)
        b, se, p = r["treat_x_post"]
        base = d[(d.treat == 1) & (d.post == 1)].y.mean() - b
        filas.append([etiqueta, nombre, b, se, p, b / base if base else np.nan, len(d)])
    bp, sp, pp = probit(S, BASE + CTRL, FE3)
    filas.append([etiqueta, "(3) probit (coeficiente)", bp, sp, pp, np.nan, len(S)])
    r, _, _ = mco(D, BASE + CTRL, FE2, y="sale_inactivo")
    filas.append([etiqueta, "chequeo: salida a inactividad", *r["treat_x_post"], np.nan, len(D)])
    return filas


def event_study(D, ref):
    d = D.copy()
    paneles = [p for p in sorted(d.panel.unique()) if p != ref]
    xs = []
    for p in paneles:
        d["ev_" + p] = d.treat * (d.panel == p)
        xs.append("ev_" + p)
    r, V, nom = mco(d, ["treat"] + xs + CTRL, ["NIVEL_ED", "REGION", "panel"])
    post = d.groupby("panel").post.max()
    return pd.DataFrame([[p, "post" if post[p] else "pre", *r["ev_" + p]] for p in paneles],
                        columns=["panel", "etapa", "coef", "ee", "p"])


resultados, eventos, tasas_all = [], [], []

# =============================================================== A. estricta (primer semestre)
A = panel_anual_primer_semestre([2019, 2021, 2022, 2023, 2024, 2025])
A["panel"] = A.anio.astype(str) + "-" + (A.anio + 1).astype(str)
A["post"] = (A.anio >= 2024).astype(int)
for nombre, trans in (("A. estricta, sin panel de transicion 2023-24", None),
                      ("A. estricta, 2023-24 como post", 1), ("A. estricta, 2023-24 como pre", 0)):
    d = A[A.anio != 2023].copy() if trans is None else A.copy()
    d["post"] = (d.anio >= 2024).astype(int)
    if trans is not None:
        d.loc[d.anio == 2023, "post"] = trans
    d["treat_x_post"] = d.treat * d.post
    resultados += did(d, nombre)
A_main = A[A.anio != 2023].copy()
A_main["post"] = (A_main.anio >= 2024).astype(int)
A_main["treat_x_post"] = A_main.treat * A_main.post

t = A.groupby(["panel", "treat"]).y.agg(["mean", "count"]).unstack()
t.columns = ["tasa_sin_hijos", "tasa_con_hijos", "n_sin_hijos", "n_con_hijos"]
t[["tasa_sin_hijos", "tasa_con_hijos"]] *= 100
t = t.reset_index()
t["version"] = "A. estricta"
tasas_all.append(t)

Pp = A_main[A_main.post == 0].copy()
txs = []
for p in sorted(Pp.panel.unique())[1:]:
    Pp["tx_" + p] = Pp.treat * (Pp.panel == p)
    txs.append("tx_" + p)
r, V, nom = mco(Pp, ["treat"] + txs + CTRL, ["NIVEL_ED", "REGION", "panel"])
F_A, p_A = wald(r, V, nom, txs)
ev = event_study(A, "2019-2020")
ev["version"] = "A. estricta"
ev.loc[ev.panel == "2023-2024", "etapa"] = "transicion"
eventos.append(ev)
print("A. tendencias paralelas previas: F(%d) = %.2f, p = %.3f" % (len(txs), F_A, p_A))

# placebos con la version estricta
pl = []
for corte in (2021, 2022):
    d = A_main[A_main.post == 0].copy()
    d["post"] = (d.anio >= corte).astype(int)
    d["treat_x_post"] = d.treat * d.post
    r, _, _ = mco(d, BASE + CTRL, FE2)
    pl.append(["placebo duplicacion en %d" % corte, *r["treat_x_post"], len(d)])
PL = pd.DataFrame(pl, columns=["chequeo", "coef", "ee", "p", "N"])

# =============================================================== B. ampliada (T1-T4)
MES = {1: 2, 2: 5, 3: 8, 4: 11}
frames = []
for y in [2019, 2021, 2022, 2023, 2024, 2025]:
    for q in (1, 2, 3, 4):
        if existe_eph(y, q) and existe_eph(y + 1, q):
            m = panel_eph(y, q)
            m["panel"] = "%dT%d" % (y, q)
            m["post"] = int(pd.Timestamp(y + 1, MES[q], 15) >= pd.Timestamp("2024-03-01"))
            frames.append(m)
B = pd.concat(frames, ignore_index=True)
B["treat_x_post"] = B.treat * B.post
resultados += did(B, "B. ampliada T1-T4")
ev = event_study(B, "2019T1")
ev["version"] = "B. ampliada T1-T4"
eventos.append(ev)
t = B.groupby(["panel", "treat"]).y.agg(["mean", "count"]).unstack()
t.columns = ["tasa_sin_hijos", "tasa_con_hijos", "n_sin_hijos", "n_con_hijos"]
t[["tasa_sin_hijos", "tasa_con_hijos"]] *= 100
t = t.reset_index()
t["version"] = "B. ampliada T1-T4"
tasas_all.append(t)

# =============================================================== C. heterogeneidad provincial
cob = cobertura_auh()
ing = ingreso_relativo_eph()
het = []
for nombre_m, D in (("A. estricta", A_main), ("B. ampliada T1-T4", B)):
    D = D.dropna(subset=["prov"]).copy()
    for expo, serie, signo in (("cobertura AUH", cob, 1), ("pobreza (ingreso relativo invertido)", ing, -1)):
        z = signo * (serie - serie.mean()) / serie.std()
        D["z"] = D.prov.map(z)
        D["treat_x_z"] = D.treat * D.z
        D["treat_x_post_x_z"] = D.treat_x_post * D.z
        D["prov_panel"] = D.prov + "_" + D.panel
        cont = ["treat", "treat_x_post", "treat_x_z", "treat_x_post_x_z"] + CTRL
        for grupo in ("hid", "prov"):
            r, _, _ = mco(D, cont, ["NIVEL_ED", "prov_panel"], grupo=grupo)
            het.append([nombre_m, expo, "cluster " + ("hogar" if grupo == "hid" else "provincia"),
                        *r["treat_x_post"], *r["treat_x_post_x_z"], len(D)])
HET = pd.DataFrame(het, columns=["version", "exposicion", "errores", "treat_x_post_en_media", "ee", "p",
                                 "treat_x_post_x_z", "ee_z", "p_z", "N"])

R = pd.DataFrame(resultados, columns=["version", "especificacion", "coef_treat_x_post", "ee", "p",
                                      "efecto_relativo", "N"])
EV = pd.concat(eventos, ignore_index=True)
TA = pd.concat(tasas_all, ignore_index=True)
print("\nRESULTADOS\n", R.round(4).to_string(index=False))
print("\nEVENT STUDY\n", EV.round(4).to_string(index=False))
print("\nHETEROGENEIDAD PROVINCIAL\n", HET.round(4).to_string(index=False))
print("\nPLACEBOS\n", PL.round(4).to_string(index=False))
guardar({"did": R, "event_study": EV, "tasas": TA, "heterogeneidad_provincial": HET, "placebos": PL,
         "tendencias": pd.DataFrame([["A. estricta, tendencias paralelas previas", len(txs), F_A, p_A]],
                                    columns=["test", "gl", "F", "p"])},
        "03_did_2024")
print("\nListo: results/03_did_2024.xlsx")
