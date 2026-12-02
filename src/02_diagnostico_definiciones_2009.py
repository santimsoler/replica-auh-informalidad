# -*- coding: utf-8 -*-
"""Diagnostico de la replica 2009: misma muestra, distintas definiciones de formalidad.

Combina la definicion de informalidad que define la muestra en t (legal o productiva) con la
definicion de formalidad del resultado en t+1, y compara con el paper el cambio del grupo de
control despues de la AUH (coeficiente Post) y la diferencia en diferencias.

  legal      : ocupado con descuento jubilatorio (PP07H) o aporte propio (PP07I)
  productiva : asalariado de empresa de mas de 5 personas o del sector publico, o patron de
               empresa de mas de 5 personas (definicion SEDLAC/CEDLAS)
"""
import pandas as pd
from comun import panel_anual_primer_semestre, mco, guardar

filas, tasas = [], []
for informal in ("formal", "formal_prod"):
    for resultado in ("formal", "formal_prod"):
        D = panel_anual_primer_semestre(range(2005, 2011), informal=informal, resultado=resultado)
        D["post"] = (D.anio >= 2009).astype(int)
        D["treat_x_post"] = D.treat * D.post
        r, _, _ = mco(D, ["treat", "post", "treat_x_post"])
        lab_m = "legal" if informal == "formal" else "productiva"
        lab_r = "legal" if resultado == "formal" else "productiva"
        filas.append([lab_m, lab_r, len(D), (D.unemp == 0).sum(), r["post"][0], r["treat_x_post"][0],
                      r["treat_x_post"][2]])
        t = D.groupby(["anio", "treat"]).y.mean().unstack() * 100
        for a, row in t.iterrows():
            tasas.append([lab_m, lab_r, "%d-%d" % (a, a + 1), row[0], row[1]])
        print("muestra %-10s resultado %-10s N=%6d  Post=%.3f  DiD=%.3f" % (lab_m, lab_r, len(D), r["post"][0],
                                                                          r["treat_x_post"][0]))
T = pd.DataFrame(filas, columns=["informalidad_en_t", "formalidad_en_t1", "N", "N_sin_desocupados",
                                 "post_control", "did", "p_did"])
# solo las combinaciones con la misma definicion en t y en t+1 miden una transicion propiamente dicha;
# en las mixtas el resultado puede valer 1 aunque la persona ya fuera "formal" en t bajo esa definicion
T["misma_definicion_t_y_t1"] = T.informalidad_en_t == T.formalidad_en_t1
T.loc[len(T)] = ["paper", "paper", 16635, 13777, 0.108, -0.0765, float("nan"), True]  # paper: p < 0,01
TS = pd.DataFrame(tasas, columns=["informalidad_en_t", "formalidad_en_t1", "panel", "tasa_sin_hijos",
                                  "tasa_con_hijos"])
print(T.round(4).to_string(index=False))

# =============================================================================================
# Otras variantes del resultado (muestra con la definicion legal)
# =============================================================================================
from comun import cargar_eph, panel_eph

for y in range(2005, 2012):
    for q in (1, 2):
        d = cargar_eph(y, q)
        ocup = d.ESTADO == 1
        g4 = d[["PP07G1", "PP07G2", "PP07G3", "PP07G4"]].eq(1).any(axis=1)
        d["formal_benef"] = (d.formal.astype(bool) | (ocup & g4)).astype(int)
        d["formal_os"] = (ocup & (d.PP07G4 == 1)).astype(int)
        d["formal_cob"] = (ocup & d.CH08.isin([1, 12, 13, 123])).astype(int)
        for c in ("formal_benef", "formal_os", "formal_cob"):
            d["hh_" + c] = d.groupby("hid")[c].transform("max")

variantes = [("aportes o algun beneficio laboral (PP07G1-G4)", "formal_benef", None),
             ("obra social por el empleo (PP07G4)", "formal_os", None),
             ("cobertura de obra social (CH08)", "formal_cob", None),
             ("legal, solo ocupados en t+1", "formal", "ocupados"),
             ("legal, solo asalariados en t+1", "formal", "asalariados")]
fv = []
for nombre, col, filtro in variantes:
    D = panel_anual_primer_semestre(range(2005, 2011), informal=col, resultado=col)
    if filtro == "ocupados":
        D = D[D.ESTADO_1 == 1]
    elif filtro == "asalariados":
        D = D[(D.ESTADO_1 == 1) & (D.CAT_OCUP_1 == 3)]
    D = D.copy()
    D["post"] = (D.anio >= 2009).astype(int)
    D["treat_x_post"] = D.treat * D.post
    r, _, _ = mco(D, ["treat", "post", "treat_x_post"])
    fv.append([nombre, len(D), r["post"][0], r["treat_x_post"][0], r["treat_x_post"][2]])
FV = pd.DataFrame(fv, columns=["variante", "N", "post_control", "did", "p_did"])
print("\nOtras variantes del resultado\n", FV.round(4).to_string(index=False))

# =============================================================================================
# Emparejamiento entre ondas y doble conteo
# =============================================================================================
em, n_doble = [], 0
for y in range(2005, 2011):
    for q in (1, 2):
        a = cargar_eph(y, q)
        b = cargar_eph(y + 1, q)
        m = a[a.CH06.between(18, 70)].merge(b[["pid", "CH04", "CH06"]], on="pid", suffixes=("", "_1"))
        ok = (m.CH04 == m.CH04_1) & (m.CH06_1 - m.CH06).between(0, 2)
        em.append(["%d-%d" % (y, y + 1), q, len(m), 100 * (~ok).mean()])
        n_doble += len(panel_eph(y, q))
EM = pd.DataFrame(em, columns=["panel", "trimestre", "emparejados_18_70", "pct_sexo_o_edad_incoherente"])
print("\nEmparejamiento\n", EM.round(1).to_string(index=False))
print("\nN contando dos veces a quien aparece en T1 y T2: %d (paper: 16.635; 40%% mas pobre: 19.838)" % n_doble)
guardar({"definiciones": T, "tasas": TS, "otras_variantes": FV, "emparejamiento": EM,
         "doble_conteo": pd.DataFrame([["N con doble conteo T1/T2", n_doble], ["N una obs. por persona", int(T.N.iloc[0])],
                                       ["paper, deciles 1-3", 16635], ["paper, deciles 1-4", 19838]],
                                      columns=["concepto", "N"])},
        "02_diagnostico_definiciones_2009")
