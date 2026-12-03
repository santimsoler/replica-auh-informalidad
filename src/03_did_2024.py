# -*- coding: utf-8 -*-
"""Diferencias en diferencias de Garganta y Gasparini aplicado a la duplicacion de la AUH (2024).

La duplicacion rige desde el 2/1/2024; por el rezago de pago, el primer cobro con monto duplicado es
de marzo de 2024.

1. Version estricta (diseno del paper): paneles anuales del primer semestre, una observacion por
   persona, mismas especificaciones (1)-(3) del Cuadro 2, MCO y efectos marginales de un probit.
   Pre: 2019-20, 2021-22, 2022-23 (los paneles con 1ra observacion en 2020 se excluyen por la
   pandemia). Post: 2024-25 y 2025-26. El panel 2023-24 (2da observacion en enero-junio de 2024) es de
   transicion: se excluye en la especificacion principal y se lo asigna a pre o post como robustez.
2. Tendencias paralelas, event study y placebos.
3. Version ampliada: paneles trimestrales T1 a T4 segun la fecha de la 2da observacion.
4. Robusteces del Cuadro 3 y 4 del paper (20% y 40% mas pobre, 25-55 anios, 1 y 3 hijos, matching,
   discontinuidad 16-17 vs 19-21 anios del hijo menor) y definicion productiva de formalidad.
5. Heterogeneidad de los Cuadros 5 y 6 (situacion laboral inicial, sexo, cantidad de hijos, jefe y
   trabajadores secundarios).
6. Incentivos hacia la informalidad (Cuadro 7): formales en t que pasan a la informalidad en t+1.
7. Dosis: peso de la AUH en el ingreso del hogar y cantidad de hijos.
8. Heterogeneidad provincial (triple diferencia) con exposicion previa y posterior a la duplicacion.
9. Efecto minimo detectable (80% de potencia, 5% a dos colas) de las especificaciones principales.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats
from comun import (panel_eph, panel_anual_primer_semestre, existe_eph, cargar_eph, mco, probit, wald,
                   cobertura_auh, ingreso_relativo_eph, exposicion_eph, monto_auh, guardar,
                   titulares_auh, pnc_invalidez, poblacion)

ANIOS = [2019, 2021, 2022, 2023, 2024, 2025]
BASE = ["treat", "post", "treat_x_post"]
CTRL = ["age", "age2", "male", "married", "jefe", "hh_size", "n_kids"]          # controles del paper
FE2 = ["NIVEL_ED", "REGION", "panel"]
FE3 = FE2 + ["sector", "PP04C"]
MDE_K = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)                            # 2,80


def preparar(D, transicion=None):
    """Excluye (None) o asigna a post (1) / pre (0) el panel de transicion 2023-24."""
    D = D[D.anio != 2023].copy() if transicion is None else D.copy()
    D["post"] = (D.anio >= 2024).astype(int)
    if transicion is not None:
        D.loc[D.anio == 2023, "post"] = transicion
    D["treat_x_post"] = D.treat * D.post
    return D


def especificaciones(D, etiqueta, efecto_marginal=True, extra=()):
    """Especificaciones (1)-(3) del Cuadro 2 del paper; MCO y probit con efecto marginal."""
    S = D[D.unemp == 0]
    filas = []
    for nombre, d, cont, dums in (("(1) sin controles", D, BASE, []),
                                  ("(2) controles + EF panel y región", D, BASE + CTRL + list(extra), FE2),
                                  ("(3) sin desocupados + sector y tamaño", S, BASE + CTRL + list(extra), FE3)):
        r, _, _ = mco(d, cont, dums)
        b, se, p = r["treat_x_post"]
        base = d[(d.treat == 1) & (d.post == 1)].y.mean() - b
        fila = [etiqueta, nombre, b, se, p, MDE_K * se, b / base if base else np.nan]
        if efecto_marginal:
            (pc, _, _), (me, sme, pme) = probit(d, cont, dums, efecto_marginal=True)
            fila += [pc, me, sme, pme]
        else:
            fila += [np.nan] * 4
        filas.append(fila + [len(d)])
    return filas


COLS = ["version", "especificacion", "mco_treat_x_post", "ee", "p", "efecto_minimo_detectable", "efecto_relativo",
        "probit_coef", "probit_efecto_marginal", "ee_em", "p_em", "N"]

# =============================================================== 1. version estricta
A = panel_anual_primer_semestre(ANIOS)
A["panel"] = A.anio.astype(str) + "-" + (A.anio + 1).astype(str)
A["post"] = (A.anio >= 2024).astype(int)
AM = preparar(A)
principal = especificaciones(AM, "estricta")
principal += especificaciones(AM, "estricta + pensión en el hogar", efecto_marginal=False, extra=["hh_pension"])[1:2]
for t, lab in ((1, "estricta, panel 2023-24 como post"), (0, "estricta, panel 2023-24 como pre")):
    principal += especificaciones(preparar(A, t), lab, efecto_marginal=False)
r, _, _ = mco(AM, BASE + CTRL, FE2, y="sale_inactivo")
principal.append(["estricta", "chequeo: salida a la inactividad", *r["treat_x_post"], np.nan, np.nan] + [np.nan] * 4 + [len(AM)])

# =============================================================== 2. tendencias, event study, placebos
Pp = AM[AM.post == 0].copy()
txs = []
for p in sorted(Pp.panel.unique())[1:]:
    Pp["tx_" + p] = Pp.treat * (Pp.panel == p)
    txs.append("tx_" + p)
r, V, nom = mco(Pp, ["treat"] + txs + CTRL, ["NIVEL_ED", "REGION", "panel"])
F_A, p_A = wald(r, V, nom, txs)
print("Tendencias paralelas previas (estricta): F(%d) = %.2f, p = %.3f" % (len(txs), F_A, p_A))


def event_study(D, ref, etapa):
    d = D.copy()
    paneles = [p for p in sorted(d.panel.unique()) if p != ref]
    xs = []
    for p in paneles:
        d["ev_" + p] = d.treat * (d.panel == p)
        xs.append("ev_" + p)
    r, _, _ = mco(d, ["treat"] + xs + CTRL, ["NIVEL_ED", "REGION", "panel"])
    return pd.DataFrame([[p, etapa(p), *r["ev_" + p]] for p in paneles], columns=["panel", "etapa", "coef", "ee", "p"])


ev_a = event_study(A, "2019-2020", lambda p: "transicion" if p == "2023-2024" else ("post" if p >= "2024" else "pre"))
ev_a.insert(0, "version", "estricta")
pl = []
for corte in (2021, 2022):
    d = AM[AM.post == 0].copy()
    d["post"] = (d.anio >= corte).astype(int)
    d["treat_x_post"] = d.treat * d.post
    r, _, _ = mco(d[d.unemp == 0], BASE + CTRL, FE3)
    pl.append(["placebo: duplicación en %d (esp. 3)" % corte, *r["treat_x_post"], len(d[d.unemp == 0])])
PL = pd.DataFrame(pl, columns=["chequeo", "coef", "ee", "p", "N"])

# =============================================================== 3. version ampliada (T1-T4)
MES = {1: 2, 2: 5, 3: 8, 4: 11}
frames = []
for y in ANIOS:
    for q in (1, 2, 3, 4):
        if existe_eph(y, q) and existe_eph(y + 1, q):
            m = panel_eph(y, q)
            m["panel"] = "%dT%d" % (y, q)
            m["post"] = int(pd.Timestamp(y + 1, MES[q], 15) >= pd.Timestamp("2024-03-01"))
            frames.append(m)
B = pd.concat(frames, ignore_index=True)
B["treat_x_post"] = B.treat * B.post
principal += especificaciones(B, "ampliada T1-T4", efecto_marginal=False)
post_b = B.groupby("panel").post.max()
ev_b = event_study(B, "2019T1", lambda p: "post" if post_b[p] else "pre")
ev_b.insert(0, "version", "ampliada T1-T4")
EV = pd.concat([ev_a, ev_b], ignore_index=True)

tasas = []
for nombre, D in (("estricta", A), ("ampliada T1-T4", B)):
    t = D.groupby(["panel", "treat"]).y.agg(["mean", "count"]).unstack()
    t.columns = ["tasa_sin_hijos", "tasa_con_hijos", "n_sin_hijos", "n_con_hijos"]
    t[["tasa_sin_hijos", "tasa_con_hijos"]] *= 100
    t = t.reset_index()
    t.insert(0, "version", nombre)
    tasas.append(t)
TA = pd.concat(tasas, ignore_index=True)

# =============================================================== 4. robusteces (Cuadros 3 y 4 del paper, modelo 3)
rob = []


def correr_rob(nombre, d, cont=BASE + CTRL, dums=FE3, peso=None):
    if peso is not None:
        d = d.loc[d.index.repeat(d[peso].astype(int))]
    r, _, _ = mco(d, cont, dums)
    rob.append([nombre, *r["treat_x_post"], len(d)])


S = AM[AM.unemp == 0]
for dmax, lab in ((2, "20% más pobre"), (4, "40% más pobre")):
    D = preparar(panel_anual_primer_semestre(ANIOS, decil_max=dmax).assign(
        panel=lambda x: x.anio.astype(str) + "-" + (x.anio + 1).astype(str)))
    correr_rob(lab, D[D.unemp == 0])
S2555 = S[S.age.between(25, 55)]
correr_rob("25-55 años", S2555)
correr_rob("25-55 años, 1 hijo vs. sin hijos", S2555[(S2555.n_kids == 1) | (S2555.treat == 0)])
correr_rob("25-55 años, 3 hijos vs. sin hijos", S2555[(S2555.n_kids == 3) | (S2555.treat == 0)])

# matching: probit de pertenecer al grupo tratado y vecino mas cercano (con reposicion) dentro de cada panel
Xv = ["age", "age2", "male", "married", "jefe", "IPCF"]
M = S.dropna(subset=Xv).copy()
Xm = np.column_stack([np.ones(len(M))] + [M[c].values.astype(float) for c in Xv] +
                     [pd.get_dummies(M[c].astype(str), drop_first=True).values.astype(float) for c in ("NIVEL_ED", "REGION")])
Xm[:, 1:7] = (Xm[:, 1:7] - Xm[:, 1:7].mean(0)) / Xm[:, 1:7].std(0)
tv = M.treat.values.astype(float)
nll = lambda b: -np.sum(tv * stats.norm.logcdf(Xm @ b) + (1 - tv) * stats.norm.logcdf(-(Xm @ b)))
bh = optimize.minimize(nll, np.zeros(Xm.shape[1]), method="BFGS").x
M["ps"] = stats.norm.cdf(Xm @ bh)
M["w"] = 0
for _, g in M.groupby("panel"):
    tr, co = g[g.treat == 1], g[g.treat == 0].sort_values("ps")
    if co.empty:
        continue
    pos = np.clip(np.searchsorted(co.ps.values, tr.ps.values), 1, len(co) - 1)
    izq, der = co.ps.values[pos - 1], co.ps.values[pos]
    elegido = np.where(np.abs(tr.ps.values - izq) <= np.abs(der - tr.ps.values), pos - 1, pos)
    dist = np.abs(co.ps.values[elegido] - tr.ps.values)
    ok = dist <= 0.05
    M.loc[tr.index[ok], "w"] = 1
    cnt = pd.Series(co.index[elegido[ok]]).value_counts()
    M.loc[cnt.index, "w"] += cnt.values
correr_rob("matching (vecino más cercano, caliper 0,05)", M[M.w > 0], peso="w")

# discontinuidad: hijo menor de 16-17 (elegible) vs. hogares sin menores cuyo hijo menor tiene 19-21 (no elegible)
Dd = S.copy()
trt = Dd.edad_menor_hijo.between(16, 17) & (Dd.edad_menor >= 16)
ctl = Dd.edad_menor_hijo.between(19, 21) & (Dd.edad_menor >= 18)
Dd = Dd[trt | ctl].copy()
Dd["treat"] = trt[trt | ctl].astype(int)
Dd["treat_x_post"] = Dd.treat * Dd.post
correr_rob("discontinuidad: hijo menor de 16-17 vs. 19-21", Dd, cont=BASE + [c for c in CTRL if c != "n_kids"])

DP = preparar(panel_anual_primer_semestre(ANIOS, informal="formal_prod", resultado="formal_prod").assign(
    panel=lambda x: x.anio.astype(str) + "-" + (x.anio + 1).astype(str)))
correr_rob("definición productiva de formalidad", DP[DP.unemp == 0])
# resultado: empleo registrado solo en el sector privado (PP04A = 2); excluye pasar a un empleo publico
DV = preparar(panel_anual_primer_semestre(ANIOS, resultado="formal_priv").assign(
    panel=lambda x: x.anio.astype(str) + "-" + (x.anio + 1).astype(str)))
correr_rob("resultado: formal en el sector privado", DV[DV.unemp == 0])
ROB = pd.DataFrame(rob, columns=["chequeo", "coef", "ee", "p", "N"])

# =============================================================== 5. heterogeneidad (Cuadros 5 y 6)
het = []


def correr_het(nombre, d, dums=FE2):
    r, _, _ = mco(d, BASE + CTRL, dums)
    het.append([nombre, *r["treat_x_post"], len(d)])


correr_het("desocupados", AM[AM.unemp == 1])
correr_het("cuentapropistas no registrados", AM[(AM.unemp == 0) & (AM.CAT_OCUP == 2)])
correr_het("asalariados no registrados", AM[(AM.unemp == 0) & (AM.CAT_OCUP == 3)])
correr_het("mujeres", AM[AM.male == 0])
correr_het("hombres", AM[AM.male == 1])
correr_het("menos de 5 hijos vs. sin hijos", AM[(AM.n_kids < 5)])
correr_het("5 hijos o más vs. sin hijos", AM[(AM.n_kids >= 5) | (AM.treat == 0)])
correr_het("jefes de hogar", AM[AM.jefe == 1])
correr_het("trabajadores secundarios", AM[AM.jefe == 0])
# secundarios segun que el jefe se formalice o no en t+1
jf = []
for y in ANIOS:
    for q in (1, 2):
        b = cargar_eph(y + 1, q)
        j = b[b.CH03 == 1].groupby("hid").formal.max().rename("jefe_formal_t1").reset_index()
        j["anio"], j["q"] = y, q
        jf.append(j)
SEC = AM[AM.jefe == 0].merge(pd.concat(jf), on=["hid", "anio", "q"], how="left")
correr_het("secundarios, el jefe sigue informal", SEC[SEC.jefe_formal_t1 == 0])
correr_het("secundarios, el jefe se formaliza", SEC[SEC.jefe_formal_t1 == 1])
HET = pd.DataFrame(het, columns=["grupo", "coef", "ee", "p", "N"])

# =============================================================== 6. formales que pasan a la informalidad (Cuadro 7)
fr = []
for y in ANIOS:
    for q in (1, 2):
        a = cargar_eph(y, q)
        b = cargar_eph(y + 1, q)
        a = a[a.CH06.between(18, 70) & (a.formal == 1) & a.DECCFR.between(1, 3) & a.NIVEL_ED.isin([1, 2, 3, 4, 7])]
        m = a.merge(b[["pid", "CH04", "CH06", "ESTADO", "formal"]], on="pid", suffixes=("", "_1"))
        m = m[(m.CH04 == m.CH04_1) & (m.CH06_1 - m.CH06).between(0, 2)].copy()
        m["anio"], m["q"] = y, q
        fr.append(m)
FI = pd.concat(fr).sort_values(["anio", "q"]).drop_duplicates(["pid", "anio"])
FI["y"] = ((FI.ESTADO_1 == 1) & (FI.formal_1 == 0)).astype(int)
FI["treat"] = (FI.n_kids > 0).astype(int)
FI["panel"] = FI.anio.astype(str)
FI["age"], FI["male"] = FI.CH06, (FI.CH04 == 1).astype(int)
FI["age2"] = FI.age ** 2
FI["married"], FI["jefe"] = FI.CH07.isin([1, 2]).astype(int), (FI.CH03 == 1).astype(int)
for c in ["NIVEL_ED", "REGION"]:
    FI[c] = FI[c].fillna(-1).astype(int)
FI = preparar(FI)
inf = []
for nombre, cont, dums in (("(1) sin controles", BASE, []), ("(2) controles + EF", BASE + CTRL, FE2)):
    r, _, _ = mco(FI, cont, dums)
    inf.append([nombre, *r["treat_x_post"], len(FI)])
INF = pd.DataFrame(inf, columns=["especificacion", "coef", "ee", "p", "N"])

# =============================================================== 7. dosis: peso de la AUH en el ingreso del hogar
auh = monto_auh()
DZ = AM.copy()
DZ["peso_auh"] = np.where(DZ.treat == 1, DZ.anio.map(auh) * DZ.n_kids.clip(upper=5) / DZ.ITF.where(DZ.ITF > 0), 0.0)
cap = DZ.loc[DZ.treat == 1, "peso_auh"].quantile(0.99)
DZ["peso_auh"] = DZ.peso_auh.clip(upper=cap)
DZ = DZ.dropna(subset=["peso_auh"])
zt = DZ[DZ.treat == 1].groupby("anio").peso_auh.agg(["mean", "std"])
DZ["z_peso"] = np.where(DZ.treat == 1, (DZ.peso_auh - DZ.anio.map(zt["mean"])) / DZ.anio.map(zt["std"]), 0.0)
DZ["post_x_z_peso"] = DZ.post * DZ.z_peso
dos = []
for nombre, d, dums in (("peso de la AUH en el ingreso (1 DE), esp. 2", DZ, FE2),
                        ("peso de la AUH en el ingreso (1 DE), esp. 3", DZ[DZ.unemp == 0], FE3)):
    r, _, _ = mco(d, BASE + CTRL + ["z_peso", "post_x_z_peso"], dums)
    dos.append([nombre, "treat_x_post (peso medio)", *r["treat_x_post"], len(d)])
    dos.append([nombre, "treat_x_post x peso", *r["post_x_z_peso"], len(d)])
DK = AM.copy()
cats = {"1 hijo": DK.n_kids == 1, "2 hijos": DK.n_kids == 2, "3 hijos": DK.n_kids == 3, "4 o más hijos": DK.n_kids >= 4}
xs = []
for k, msk in cats.items():
    c = "tp_" + k.split()[0]
    DK["t_" + c], DK[c] = msk.astype(int), (msk & (DK.post == 1)).astype(int)
    xs += ["t_" + c, c]
r, _, _ = mco(DK, ["post"] + xs + [c for c in CTRL if c != "n_kids"], FE2)
for k in cats:
    dos.append(["por cantidad de hijos, esp. 2", k, *r["tp_" + k.split()[0]], len(DK)])
DOS = pd.DataFrame(dos, columns=["modelo", "termino", "coef", "ee", "p", "N"])
desc_peso = DZ[DZ.treat == 1].groupby("anio").peso_auh.describe()[["count", "mean", "25%", "50%", "75%"]].reset_index()

# =============================================================== 8. heterogeneidad provincial (triple diferencia)
_pob = poblacion().query("anio == 2023").set_index("prov").poblacion
_pnc = pnc_invalidez().query("anio == 2023").set_index("prov").pnc_inv
expos = {"cobertura AUH (BESS may-2026)": cobertura_auh(),
         "PNC por invalidez cada 100 hab. (2023, previa)": 100 * _pnc / _pob,
         "AUH + PNC cada 100 hab.": 100 * (titulares_auh() + _pnc) / _pob,
         "menores en hogares sin empleo registrado (EPH 2022-23, previa)": exposicion_eph(),
         "pobreza: ingreso relativo invertido (EPH 2019-23, previa)": -ingreso_relativo_eph()}
hp = []
for nombre_m, D in (("estricta", AM), ("ampliada T1-T4", B)):
    D = D.dropna(subset=["prov"]).copy()
    D["prov_panel"] = D.prov + "_" + D.panel
    for expo, serie in expos.items():
        z = (serie - serie.mean()) / serie.std()
        D["z"] = D.prov.map(z)
        D["treat_x_z"] = D.treat * D.z
        D["treat_x_post_x_z"] = D.treat_x_post * D.z
        cont = ["treat", "treat_x_post", "treat_x_z", "treat_x_post_x_z"] + CTRL
        for grupo in ("hid", "prov"):
            r, _, _ = mco(D, cont, ["NIVEL_ED", "prov_panel"], grupo=grupo)
            hp.append([nombre_m, expo, "hogar" if grupo == "hid" else "provincia",
                       *r["treat_x_post"], *r["treat_x_post_x_z"], len(D)])
HP = pd.DataFrame(hp, columns=["version", "exposicion", "cluster", "treat_x_post_en_media", "ee", "p",
                               "treat_x_post_x_z", "ee_z", "p_z", "N"])

# 8b. Las PNC no dependen de tener hijos: si los beneficios frenan la formalizacion, la tasa de formalizacion
# de toda la poblacion del paper (con y sin hijos) deberia caer mas despues de 2024 donde la exposicion es mayor.
# formal en t+1 = post x z_prov + controles + EF provincia, panel y nivel educativo; cluster por provincia.
dd = []
for nombre_m, D in (("estricta", AM), ("ampliada T1-T4", B)):
    D = D.dropna(subset=["prov"]).copy()
    for expo, serie in expos.items():
        D["post_x_z"] = D.post * D.prov.map((serie - serie.mean()) / serie.std())
        for grupo_m, d in (("todos", D), ("sin hijos", D[D.treat == 0]), ("con hijos", D[D.treat == 1])):
            ctrl = CTRL if grupo_m == "todos" else [c for c in CTRL if c != "n_kids"]
            r, _, _ = mco(d, ["post_x_z"] + ctrl + (["treat"] if grupo_m == "todos" else []),
                          ["NIVEL_ED", "prov", "panel"], grupo="prov")
            dd.append([nombre_m, expo, grupo_m, *r["post_x_z"], len(d)])
DD = pd.DataFrame(dd, columns=["version", "exposicion", "muestra", "post_x_z", "ee", "p", "N"])

P = pd.DataFrame(principal, columns=COLS)
for nombre, t in (("PRINCIPAL", P), ("PLACEBOS", PL), ("ROBUSTEZ", ROB), ("HETEROGENEIDAD", HET),
                  ("FORMAL A INFORMAL", INF), ("DOSIS", DOS), ("PROVINCIAL", HP), ("BENEFICIOS Y FORMALIZACION DE LOS POBRES", DD),
                  ("EVENT STUDY", EV)):
    print("\n" + nombre + "\n" + t.round(4).to_string(index=False))
guardar({"principal": P, "event_study": EV, "tasas": TA, "placebos": PL, "robustez": ROB, "heterogeneidad": HET,
         "formal_a_informal": INF, "dosis": DOS, "peso_auh_descriptivo": desc_peso, "heterogeneidad_provincial": HP,
         "beneficios_pobres": DD,
         "tendencias": pd.DataFrame([["estricta, tendencias paralelas previas", len(txs), F_A, p_A]],
                                    columns=["test", "gl", "F", "p"])}, "03_did_2024")
print("\nListo: results/03_did_2024.xlsx")
