# -*- coding: utf-8 -*-
"""PNC y empleo registrado con los censos 2010 y 2022: todos los departamentos, incluido el interior que la EPH
no cubre, y exposicion de cada aglomerado de la EPH medida con el censo.

Datos: data/censo/censo{2010,2022}_dpto_aglo.csv (script 37a).
  Exposicion: proporcion de personas de 18 a 59 anios que cobran "solo pension no contributiva" (2010) o
  "solo pension de otro tipo" (2022, incluye las no contributivas). Validacion: correlacion con las PNC por
  departamento del BESS (mayo 2024) sobre la poblacion de 18 a 59 del RENAPER (agosto 2024).
  Resultados: empleo registrado (le descuentan o aporta) sobre ocupados y sobre poblacion de 18 a 64;
  asalariados con descuento; cuentapropistas que aportan; ocupados sobre poblacion.

1. Departamentos (diferencias largas 2010-2022, comparando dentro de cada provincia):
     D y_d = efectos de provincia + beta * D PNC_d + gamma * y_d,2010 + e_d
   ponderado por la poblacion de 18 a 64 de 2010, errores por provincia, inferencia por aleatorizacion
   permutando D PNC dentro de cada provincia (999). Variantes: solo la parte urbana, sin el GBA, con el nivel
   de PNC de 2010 como exposicion.
2. Aglomerados de la EPH: proporcion de PNC de 18-59 en 2022 en la parte urbana de los departamentos que
   forman cada aglomerado (exposicion acumulada desde 2003, cuando casi no habia PNC), y se reestima el
   disenio del script 36 (region x panel, control PBG, RI dentro de la region) con esa exposicion.
"""
import os
import re
import difflib
import unicodedata
import numpy as np
import pandas as pd
from scipy import stats
import comun
from comun import DATA, guardar, FIG, REGION_PROV, mco

rng = np.random.default_rng(2026)
CEN = os.path.join(DATA, "censo")
# PNC_INVALIDEZ=1: exposicion sin las mujeres con 7 hijos o mas (aproxima la PNC por invalidez)
INV = os.environ.get("PNC_INVALIDEZ", "0") == "1"
PNCV = "pnc_inv18_59" if INV else "pnc18_59"
SUF = "_invalidez" if INV else ""
# PNC_SIN_REG=1 (con PNC_INVALIDEZ=1): la exposicion excluye a los pensionados que declaran empleo registrado,
# que por la incompatibilidad legal serian errores de declaracion o pensiones mal clasificadas
SIN_REG = os.environ.get("PNC_SIN_REG", "0") == "1"
if SIN_REG:
    PNCV, SUF = "pnc_inv_noreg", "_invalidez_sin_registrados"
PROV_COD = {2: "caba", 6: "buenos aires", 10: "catamarca", 14: "cordoba", 18: "corrientes", 22: "chaco", 26: "chubut",
            30: "entre rios", 34: "formosa", 38: "jujuy", 42: "la pampa", 46: "la rioja", 50: "mendoza", 54: "misiones",
            58: "neuquen", 62: "rio negro", 66: "salta", 70: "san juan", 74: "san luis", 78: "santa cruz",
            82: "santa fe", 86: "santiago del estero", 90: "tucuman", 94: "tierra del fuego"}
VARS = ["pob", "pob18_59", "pen18_59", "pnc18_59", "pnc_inv18_59", "pnc_inv_noreg", "pob18_64", "ocup18_64", "formal18_64", "asal18_64", "asal_desc",
        "cp18_64", "cp_aporta"]


def nz(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def cargar(anio, urbano=False):
    d = pd.read_csv(os.path.join(CEN, "censo%d_dpto_aglo.csv" % anio))
    if "pnc_inv18_59" not in d:
        d["pnc_inv18_59"] = d.pnc18_59
    d["pnc_inv_noreg"] = d.pnc_inv18_59 - (d.pnc_inv_formal if "pnc_inv_formal" in d else 0)
    d = d[d.dpto > 0]
    if urbano:
        d = d[d.urp == 1]
    d["dpto"] = np.where(d.dpto // 1000 == 2, 2000, d.dpto)       # CABA como un solo departamento
    return d.groupby("dpto")[VARS].sum()


def indicadores(T):
    return pd.DataFrame({"pnc": 100 * T[PNCV] / T.pob18_59, "pen": 100 * T.pen18_59 / T.pob18_59,
                         "formal_ocup": 100 * T.formal18_64 / T.ocup18_64, "formal_pob": 100 * T.formal18_64 / T.pob18_64,
                         "asal_desc": 100 * T.asal_desc / T.asal18_64, "cp_aporta": 100 * T.cp_aporta / T.cp18_64,
                         "ocup_pob": 100 * T.ocup18_64 / T.pob18_64, "pob18_64": T.pob18_64})


def panel(urbano=False):
    A, B = indicadores(cargar(2010, urbano)), indicadores(cargar(2022, urbano))
    P = A.join(B, lsuffix="_10", rsuffix="_22", how="inner")
    P = P[(P.pob18_64_10 > 500)]
    P["prov"] = (P.index // 1000).map(PROV_COD)
    for v in ["pnc", "pen", "formal_ocup", "formal_pob", "asal_desc", "cp_aporta", "ocup_pob"]:
        P["d_" + v] = P[v + "_22"] - P[v + "_10"]
    return P


# ---------------------------------------------------------------- nombres de departamentos
DN = pd.read_csv(os.path.join(DATA, "censo_raw", "dpto2022.csv"), encoding="utf-8", encoding_errors="replace") \
    if os.path.exists(os.path.join(DATA, "censo_raw", "dpto2022.csv")) else None
if DN is None:
    import zipfile
    DN = pd.read_csv(zipfile.ZipFile(os.path.join(DATA, "censo_raw", "ARG2022.zip")).open("dpto.csv"),
                     encoding="utf-8", encoding_errors="replace")
NOM = DN.set_index("dpto").nomdpto
NOM.loc[2000] = "CABA"

P = panel()
print("Exposicion:", PNCV)
print("Departamentos:", len(P), "| PNC 18-59: %.2f%% (2010) -> %.2f%% (2022), ponderado"
      % (np.average(P.pnc_10, weights=P.pob18_64_10), np.average(P.pnc_22, weights=P.pob18_64_10)))
cor = P[P.prov == "corrientes"][["pnc_10", "pnc_22", "d_pnc", "formal_ocup_10", "formal_ocup_22", "d_formal_ocup"]].copy()
cor.index = cor.index.map(lambda c: NOM.get(c, c))
pd.set_option("display.width", 230)
print("\nCorrientes por departamento (%)\n", cor.round(2).sort_values("pnc_22").to_string())

# ---------------------------------------------------------------- validacion con el BESS 2024 + RENAPER
import openpyxl
ws = openpyxl.load_workbook(os.path.join(DATA, "bess_departamentos", "boletin_provincias_departamentos_2024.xlsx"),
                            read_only=True)["6.1"]
fil, prov = [], None
for r in list(ws.iter_rows(values_only=True))[7:]:
    if r[0]:
        prov = r[0]
    if r[1] and not str(r[1]).startswith("Total") and r[9] is not None and prov:
        fil.append((nz(prov), str(r[1]), float(r[9])))
BS = pd.DataFrame(fil, columns=["prov", "dep", "pnc_bess"])
RN = pd.read_csv(os.path.join(DATA, "renaper", "poblacion_identificada_departamento_agosto_2024.csv"), dtype={"departamento_id": str})
eda = RN.edad_quinquenal.astype(str).str.extract(r"^(\d+)")[0].astype(float)
RN = RN[eda.between(20, 55)]          # 20 a 59 anios (grupos quinquenales)
RN["dpto"] = pd.to_numeric(RN.departamento_id, errors="coerce")
POB_R = RN.groupby("dpto").cantidad.sum()
BS["pk"] = BS.prov.map({nz(v): k for k, v in PROV_COD.items()} | {"ciudadautonomadebuenosaires": 2, "cabuenosaires": 2})
cand = DN.assign(pk=DN.dpto // 1000, n=DN.nomdpto.map(nz))


def match(r):
    c = cand[cand.pk == r.pk]
    if c.empty:
        return np.nan
    sc = c.n.map(lambda x: difflib.SequenceMatcher(None, x, nz(r.dep)).ratio())
    return c.dpto.iloc[int(sc.argmax())] if sc.max() >= 0.8 else np.nan


BS["dpto"] = BS.apply(match, axis=1)
BS = BS.dropna(subset=["dpto"]).groupby("dpto").pnc_bess.sum()
V = pd.DataFrame({"bess": 100 * BS / POB_R.reindex(BS.index)}).join(P[["pnc_22"]], how="inner").dropna()
print("\nValidacion: PNC del BESS 2024 / poblacion RENAPER 18-59 contra 'solo pension de otro tipo' del censo 2022: "
      "correlacion %.2f en %d departamentos" % (V.corr().iloc[0, 1], len(V)))

# ---------------------------------------------------------------- 1. departamentos: diferencias largas
def regresion(P, y, x="d_pnc", extra=(), nperm=999):
    w = P.dropna(subset=[y, x, y.replace("d_", "") + "_10"]).copy()
    provs = sorted(w.prov.unique())
    for pr in provs[1:]:
        w["pv_" + pr.replace(" ", "_")] = (w.prov == pr).astype(int)
    fe = ["pv_" + p.replace(" ", "_") for p in provs[1:]]
    xs = [x, y.replace("d_", "") + "_10"] + list(extra) + fe
    r, _, _ = mco(w, xs, [], y=y, grupo="prov", peso="pob18_64_10")
    b = r[x][0]
    sims = []
    for _ in range(nperm):
        w2 = w.copy()
        w2[x] = w.groupby("prov")[x].transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
        sims.append(mco(w2, xs, [], y=y, grupo="prov", peso="pob18_64_10")[0][x][0])
    return b, r[x][1], r[x][2], np.mean(np.abs(sims) >= abs(b) - 1e-12), len(w), w[x].std()


FIL = []
C22 = pd.read_csv(os.path.join(CEN, "censo2022_dpto_aglo.csv"))
sh = C22.assign(g=C22.aglo == 1).groupby("dpto").apply(lambda z: z.pob[z.g].sum() / z.pob.sum())
GBA = sh[sh > 0.5].index.tolist()          # partidos del Gran Buenos Aires (aglomerado 1 del censo)
VARIANTES = {"todos los departamentos": P, "solo parte urbana": panel(urbano=True),
             "sin CABA ni conurbano": P[(P.prov != "caba") & ~P.index.isin(GBA)]}
for nom, Pv in VARIANTES.items():
    for y in ["d_formal_ocup", "d_formal_pob", "d_asal_desc", "d_cp_aporta", "d_ocup_pob"]:
        b, se, p, pri, n, sd = regresion(Pv, y, nperm=499 if nom != "todos los departamentos" else 999)
        FIL.append([nom, "cambio PNC 2010-22", y, b, se, p, pri, sd * b, n])
    print("  listo:", nom)
P["pnc_10x"] = P.pnc_10
for y in ["d_formal_ocup", "d_formal_pob"]:
    b, se, p, pri, n, sd = regresion(P, y, x="pnc_10x", nperm=499)
    FIL.append(["todos los departamentos", "nivel PNC 2010", y, b, se, p, pri, sd * b, n])
R1 = pd.DataFrame(FIL, columns=["muestra", "exposicion", "resultado", "beta_pp_por_pp", "ee", "p_cluster", "p_RI",
                                "efecto_1_desvio_pp", "N"])
print("\n1. Departamentos, diferencias largas 2010-2022 dentro de cada provincia\n", R1.round(3).to_string(index=False))

# ---------------------------------------------------------------- placebo: el cambio 2001-2010 (antes)
C01 = indicadores(cargar(2001))[["formal_ocup", "formal_pob", "asal_desc", "cp_aporta", "ocup_pob"]].add_suffix("_01")
P2 = P.join(C01, how="inner")
for v in ["formal_ocup", "formal_pob", "asal_desc", "cp_aporta", "ocup_pob"]:
    P2["pre_" + v] = P2[v + "_10"] - P2[v + "_01"]
    P2[v + "_01b"] = P2[v + "_01"]
FIL2 = []
for v in ["formal_ocup", "formal_pob", "asal_desc"]:
    # placebo: cambio previo 2001-2010 contra la expansion posterior 2010-2022
    w = P2.copy()
    w["pre_y"] = w["pre_" + v]
    w["pre_y_10"] = w[v + "_01"]          # control por el nivel inicial (2001) en el placebo
    b, se, p, pri, n, sd = regresion(w.rename(columns={"pre_y": "d_pre", "pre_y_10": "pre_10"}), "d_pre", nperm=499)
    FIL2.append(["placebo: cambio 2001-2010", v, b, se, p, pri, sd * b, n])
    # principal controlando por la tendencia previa del departamento
    b, se, p, pri, n, sd = regresion(P2, "d_" + v, extra=["pre_" + v], nperm=499)
    FIL2.append(["2010-2022 controlando cambio 2001-2010", v, b, se, p, pri, sd * b, n])
R2 = pd.DataFrame(FIL2, columns=["especificacion", "resultado", "beta_pp_por_pp", "ee", "p_cluster", "p_RI",
                                 "efecto_1_desvio_pp", "N"])
print("\nPlacebo y tendencia previa (departamentos con censo 2001)\n", R2.round(3).to_string(index=False))

# ---------------------------------------------------------------- figura: dispersion dentro de provincia
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
w = P.copy()
for c in ("d_pnc", "d_formal_ocup"):
    w[c + "_r"] = w[c] - w.groupby("prov")[c].transform(lambda s: np.average(s, weights=w.loc[s.index, "pob18_64_10"]))
w["bin"] = pd.qcut(w.d_pnc_r, 20, labels=False, duplicates="drop")
bb = w.groupby("bin").apply(lambda z: pd.Series({"x": np.average(z.d_pnc_r, weights=z.pob18_64_10),
                                                 "y": np.average(z.d_formal_ocup_r, weights=z.pob18_64_10)}))
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.scatter(w.d_pnc_r, w.d_formal_ocup_r, s=np.sqrt(w.pob18_64_10) / 15, color="#5b8fc7", alpha=0.25, lw=0)
ax.scatter(bb.x, bb.y, color="#c0632b", s=28, zorder=3, label="promedio por veintil")
for nom, cod in (("Corrientes Capital", 18021), ("Goya", 18070), ("Lavalle", 18091), ("San Roque", 18161)):
    if cod in w.index:
        ax.annotate(nom, (w.loc[cod, "d_pnc_r"], w.loc[cod, "d_formal_ocup_r"]), fontsize=7)
ax.axhline(0, color="#333333", lw=0.6)
ax.axvline(0, color="#333333", lw=0.6)
ax.set_xlabel("cambio de PNC 18-59 2010-2022 (pp), respecto de su provincia")
ax.set_ylabel("cambio de empleo registrado / ocupados (pp), resp. provincia")
ax.set_title("Departamentos: expansion de PNC y empleo registrado (censos 2010 y 2022)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig28_pnc_censos_departamentos%s%s.png" % (SUF, comun.SUFIJO)))
P.index.name = "dpto"
guardar({"departamentos": P.reset_index().assign(nombre=lambda d: d.dpto.map(NOM)), "diferencias_largas": R1,
         "placebo": R2, "validacion_bess": V.reset_index()}, "37b_pnc_censos_departamentos" + SUF)
print("\nListo")
