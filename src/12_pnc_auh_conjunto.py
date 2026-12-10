# -*- coding: utf-8 -*-
"""Efecto conjunto de las PNC por invalidez y la AUH sobre el empleo formal de la poblacion de bajos ingresos,
con las 24 provincias.

Las dos prestaciones son incompatibles con el empleo registrado del titular. Las PNC crecen de forma
gradual (2004-2015 y 2021-2023); la AUH empieza de golpe en dic-2009 y se duplica en 2024.

Resultado: empleo formal / poblacion de 18 a 64 anios de los deciles 1-3 (EPH; panel de 09_pnc_bajos_ingresos).
Exposicion a la AUH (no hay serie historica de titulares por provincia): titulares potenciales cada 100
habitantes, medidos ANTES de su creacion con la EPH 2008 (hogares con menores de 18 y sin ningun miembro con
empleo registrado, ponderados con PONDERA). Se compara con los titulares efectivos de mayo de 2026 (BESS).

    emp_formal_pt = a_p + d_t + bP * PNC_pt + bA * AUH_p * 1[t >= 2010] + bD * AUH_p * 1[t >= 2024]
                    + g * log VAB predicho_pt + e_pt
Indice conjunto: beneficios_pt = PNC_pt + AUH_p * 1[t >= 2010] (beneficiarios incompatibles cada 100 hab.).
Se reportan bP, bA, bD, la prueba conjunta bP = bA = 0 y el efecto implicito para cada provincia entre 2004 y
2015 (bP * cambio de PNC + bA * AUH). Errores agrupados por provincia y wild bootstrap.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from comun import RES, SUFIJO, cargar_eph, titulares_auh, poblacion, mco_fe, demean, _cr1, guardar, PROVS

D = pd.read_csv(os.path.join(RES, "09_pnc_bajos_ingresos%s__datos_provincia_anio.csv" % SUFIJO))

# ---------------------------------------------------------------- AUH potencial en 2008 (EPH)
pot = []
for q in (1, 2):
    d = cargar_eph(2008, q)
    d = d[d.prov.notna()]
    jefes = d[(d.CH03 == 1) & (d.n_kids > 0) & (d.hh_formal == 0)]
    pot.append(100 * jefes.groupby("prov").PONDERA.sum() / d.groupby("prov").PONDERA.sum())
AUH = pd.concat(pot, axis=1).mean(axis=1).rename("auh100_2008")
pob26 = poblacion().query("anio == 2026").set_index("prov").poblacion
real = (100 * titulares_auh() / pob26).rename("auh100_2026")
pob24 = poblacion().query("anio == 2024").set_index("prov").poblacion
real24 = (100 * titulares_auh(2024) / pob24).rename("auh100_2024")
print("Correlaciones de la exposicion a la AUH:\n", pd.concat([AUH, real24, real], axis=1).corr().round(2))
# version alternativa: titulares efectivos de mayo de 2024 (variable de entorno AUH_EXPO=2024)
EXPO_AUH = os.environ.get("AUH_EXPO", "2008")
D["auh100"] = D.prov.map(AUH if EXPO_AUH == "2008" else real24)
print("Exposicion a la AUH usada:", "hogares elegibles EPH 2008" if EXPO_AUH == "2008" else "titulares mayo 2024")
D["auh_post"] = D.auh100 * (D.anio >= 2010)
D["auh_dup"] = D.auh100 * (D.anio >= 2024)
D["beneficios"] = D.pnc100 + D.auh_post
D["fe_anio"] = D.anio.astype(str)
D = D.dropna(subset=["l_vab_pred", "auh100"]).reset_index(drop=True)


def conjunta(d, xs, test, fes):
    """Coeficientes con cluster por provincia y prueba F de que los de `test` son cero."""
    M = demean(np.column_stack([d.emp_formal.values] + [d[x].values for x in xs]), [d[f].values for f in fes])
    yt, X = M[:, 0], M[:, 1:]
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ yt
    V = _cr1(X, yt - X @ b, pd.factorize(d.prov)[0], XtX)
    j = [xs.index(t) for t in test]
    F = b[j] @ np.linalg.inv(V[np.ix_(j, j)]) @ b[j] / len(j)
    return b, V, F, stats.f.sf(F, len(j), d.prov.nunique() - 1)


filas, pruebas = [], []
ESPECS = [("PNC sola", ["pnc100"]),
          ("AUH sola", ["auh_post", "auh_dup"]),
          ("PNC y AUH", ["pnc100", "auh_post", "auh_dup"]),
          ("indice conjunto (PNC + AUH)", ["beneficios", "auh_dup"])]
for fe_lab, fes in (("EF provincia y anio", ["prov", "fe_anio"]),):
    for ctrl_lab, ctrl in (("sin control", []), ("+ log VAB predicho", ["l_vab_pred"])):
        for nombre, xs in ESPECS:
            tab, n, G = mco_fe(D, "emp_formal", xs + ctrl, fes, xs)
            for _, r in tab.iterrows():
                filas.append([ctrl_lab, nombre, r.variable, *r.iloc[1:].tolist(), n, G])
            if nombre == "PNC y AUH":
                b, V, F, pF = conjunta(D, xs + ctrl, ["pnc100", "auh_post"], fes)
                pruebas.append([ctrl_lab, "PNC = AUH = 0", F, pF])
T = pd.DataFrame(filas, columns=["control", "especificacion", "variable", "coef_pp_por_beneficiario_cada_100hab",
                                 "ee_cluster_prov", "p_cluster", "p_wild", "N", "provincias"])
PR = pd.DataFrame(pruebas, columns=["control", "prueba", "F", "p"])
pd.set_option("display.width", 220)
print("\nEmpleo formal de los pobres 18-64 (pp)\n", T.round(3).to_string(index=False))
print("\nPrueba conjunta\n", PR.round(3).to_string(index=False))

# ---------------------------------------------------------------- efecto implicito por provincia, 2004-2015
c = T[(T.control == "+ log VAB predicho") & (T.especificacion == "PNC y AUH")].set_index("variable")
bP, bA = c.loc["pnc100", "coef_pp_por_beneficiario_cada_100hab"], c.loc["auh_post", "coef_pp_por_beneficiario_cada_100hab"]
w04 = D[D.anio == 2004].set_index("prov").pnc100
w14 = D[D.anio == 2015].set_index("prov").pnc100
EP = pd.DataFrame({"pnc_2004": w04, "pnc_2015": w14, "auh100_2008": AUH, "auh100_2024": real24, "auh100_2026": real})
EP["efecto_pnc_pp"] = bP * (EP.pnc_2015 - EP.pnc_2004)
EP["efecto_auh_pp"] = bA * (EP.auh100_2008 if EXPO_AUH == "2008" else EP.auh100_2024)
EP["efecto_conjunto_pp"] = EP.efecto_pnc_pp + EP.efecto_auh_pp
emp04 = D[D.anio == 2004].set_index("prov").emp_formal
EP["emp_formal_2004"] = emp04
EP = EP.sort_values("efecto_conjunto_pp").reset_index().rename(columns={"index": "prov"})
print("\nEfecto implicito 2004-2015 (con VAB predicho)\n", EP.round(2).to_string(index=False))

guardar({"coeficientes": T, "prueba_conjunta": PR, "efecto_por_provincia": EP,
         "auh_potencial": pd.concat([AUH, real24, real], axis=1).reset_index().rename(columns={"index": "prov"})},
        "12_pnc_auh_conjunto" + ("" if EXPO_AUH == "2008" else "_titulares2024"))
print("\nListo: results/12_pnc_auh_conjunto.xlsx")
