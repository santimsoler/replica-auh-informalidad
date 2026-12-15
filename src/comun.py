# -*- coding: utf-8 -*-
"""Funciones compartidas: rutas, lectura de datos, armado de paneles EPH y estimadores.

Todos los estimadores estan implementados con numpy/scipy (sin statsmodels) para que el
codigo corra en cualquier entorno con las dependencias de requirements.txt.
"""
import glob
import os
import re
import zipfile
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy import stats, optimize

warnings.filterwarnings("ignore")

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(RAIZ, "data")
RES = os.path.join(RAIZ, "results")
FIG = os.path.join(RES, "figuras")
os.makedirs(FIG, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", "9999"))

# ---------------------------------------------------------------------------------------------
# Provincias
# ---------------------------------------------------------------------------------------------
PROVS = sorted(["caba", "buenos aires", "catamarca", "chaco", "chubut", "cordoba", "corrientes",
                "entre rios", "formosa", "jujuy", "la pampa", "la rioja", "mendoza", "misiones",
                "neuquen", "rio negro", "salta", "san juan", "san luis", "santa cruz", "santa fe",
                "santiago del estero", "tierra del fuego", "tucuman"])

# aglomerado EPH -> jurisdiccion (GBA, CABA y resto de Buenos Aires se agrupan como en el BESS)
AGLO_PROV = {33: "buenos aires", 2: "buenos aires", 3: "buenos aires", 34: "buenos aires",
             38: "buenos aires", 32: "caba", 4: "santa fe", 5: "santa fe", 6: "entre rios",
             14: "entre rios", 13: "cordoba", 36: "cordoba", 7: "misiones", 8: "chaco",
             12: "corrientes", 15: "formosa", 9: "chubut", 91: "chubut", 10: "mendoza",
             26: "san luis", 27: "san juan", 17: "neuquen", 93: "rio negro", 20: "santa cruz",
             31: "tierra del fuego", 18: "santiago del estero", 19: "jujuy", 22: "catamarca",
             23: "salta", 25: "la rioja", 29: "tucuman", 30: "la pampa"}


def norm_prov(s):
    """Normaliza nombres de jurisdicciones de las distintas fuentes."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    s = re.sub(r"^\d+-", "", s)
    s = re.sub(r"\(\d+\)", "", s).strip()
    s = re.sub(r"^(provincia del |provincia de |prov\. de )", "", s)
    s = re.sub(r"\s+", " ", s)
    if s.startswith("tierra del fuego"):
        return "tierra del fuego"
    alias = {"ciudad autonoma de bs. as.": "caba", "capital federal - ciudad de buenos aires": "caba",
             "ciudad autonoma de buenos aires": "caba", "c.a.b.a": "caba", "ciudad": "caba",
             "capital federal": "caba", "partidos de gba": "buenos aires",
             "resto de buenos aires": "buenos aires", "sgo. del estero": "santiago del estero",
             "sante fe": "santa fe"}
    return alias.get(s, s)


# ---------------------------------------------------------------------------------------------
# EPH
# ---------------------------------------------------------------------------------------------
COLS_EPH = ["CODUSU", "NRO_HOGAR", "COMPONENTE", "REGION", "AGLOMERADO", "CH03", "CH04", "CH06",
            "CH07", "CH08", "NIVEL_ED", "ESTADO", "CAT_OCUP", "PP07H", "PP07I", "PP07G1", "PP07G2",
            "PP07G3", "PP07G4", "PP04A", "PP04C", "PP04C99", "PP04B_COD", "IPCF", "ITF", "DECCFR", "V2_M",
            "PONDERA", "P21", "PP3E_TOT", "V5_M", "V21_M", "T_VI",
            # cuestionario redisenado (bases desde 2024T1): ingresos por fuente y aportes de los independientes
            "V2_01_M", "V2_02_M", "V2_03_M", "V5_01_M", "V5_02_M", "V5_03_M", "PP05I",
            # caracteristicas del trabajo independiente (modelo de inscripcion, script 30)
            "PP04G", "PP04D_COD", "PP05B2_ANO", "PP05B2_MES", "PP05C_1", "PP05C_2", "PP05C_3", "PP05E", "PP05F",
            "PP05H", "INTENSI", "CH15"]

# Umbral de ingreso de la ocupacion principal (P21) por encima del cual Garganta y Gasparini clasifican a un
# cuentapropista como formal: mayor P21 de los cuentapropistas que su base clasifica como informales
# (deducido emparejando su base con la EPH; ver 00_replica_exacta_autores.py). Solo 2005-2011.
UMBRAL_CP = {(2005, 1): 580, (2005, 2): 600, (2006, 1): 600, (2006, 2): 600, (2007, 1): 600, (2007, 2): 650,
             (2008, 1): 720, (2008, 2): 800, (2009, 1): 900, (2009, 2): 900, (2010, 1): 1000, (2010, 2): 1040,
             (2011, 1): 1400, (2011, 2): 1450}
PCTL_UMBRAL_CP = 0.255
# Definicion de formalidad que usan todos los scripts: "legal" (por defecto) o "gg" (la de Garganta y
# Gasparini). Se elige con la variable de entorno FORMALIDAD=gg; los resultados se guardan con sufijo _def_gg.
DEFINICION = os.environ.get("FORMALIDAD", "legal")
SUFIJO = "" if DEFINICION == "legal" else "_def_" + DEFINICION + (
    "_pp07i" if DEFINICION == "calib" and os.environ.get("CALIB_PP07I", "0") == "1" else "") + (
    "_rama" if DEFINICION == "calib" and os.environ.get("CALIB_RAMA", "0") == "1" else "") + (
    "_ml" if DEFINICION == "calib" and os.environ.get("CALIB_ML", "0") == "1" else "")
_cache = {}


def _archivo_eph(y, q):
    """2003-2015: sitio anterior del INDEC (Stata), en data/eph_2005_2011 o data/eph_2003_2015.
    2016 en adelante: bases usuarias en texto, en data/eph."""
    usu = os.path.join(DATA, "eph", "EPH_usu_%d_Trim_%d_txt.zip" % (q, y))
    if os.path.exists(usu):
        return usu
    if y <= 2015:
        for carpeta in ("eph_2005_2011", "eph_2003_2015"):
            r = os.path.join(DATA, carpeta, "t%d%02d_dta.zip" % (q, y % 100))
            if os.path.exists(r):
                return r
        return os.path.join(DATA, "eph_2003_2015", "t%d%02d_dta.zip" % (q, y % 100))
    return os.path.join(DATA, "eph", "EPH_usu_%d_Trim_%d_txt.zip" % (q, y))


def existe_eph(y, q):
    return os.path.exists(_archivo_eph(y, q))


def monotributistas_nacional():
    """Cotizantes monotributistas a diciembre de cada anio (boletines de Seguridad Social de AFIP/ARCA,
    cuadro 1). No incluye a quienes ademas aportan en relacion de dependencia o como autonomos: es el
    monotributo como ocupacion principal. Sin dato: 2005 y 2020 (interpolacion geometrica); 2025-2026 se
    extienden con la variacion del monotributo en los boletines de ANSES por jurisdiccion (mayo)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "arca_ss", "*.xls"))):
        n = os.path.basename(f)
        if "subsistema" in n or n.startswith("2005_"):
            continue
        d = pd.read_excel(f, sheet_name=[h for h in pd.ExcelFile(f).sheet_names
                                         if re.fullmatch(r"cuadro\s*(n[º°o]\s*)?1", h.strip().lower())][0], header=None)
        txt = d.astype(str).apply(lambda c: c.str.lower())
        filas = [i for i in d.index if txt.loc[i].str.contains("monotributistas sin aportes|cotizantes monotributistas").any()]
        for i in filas:
            v = pd.to_numeric(d.loc[i], errors="coerce").dropna()
            v = v[v > 100000]
            if len(v):
                out[int(n[:4])] = float(v.iloc[-1])           # diciembre (ultima columna con dato)
                break
    S = pd.Series(out).sort_index()
    for a in (2005, 2020):
        S[a] = np.sqrt(S[a - 1] * S[a + 1])
    A = aportantes_por_regimen().groupby("anio").monotributo.sum()
    for a in (2025, 2026):
        if a in A.index:
            S[a] = S[a - 1] * A[a] / A[a - 1]
    return S.sort_index()


def monotributistas_provincia():
    """Monotributistas (ocupacion principal) por provincia a diciembre de cada anio, 2003-2026.
    Total nacional (monotributistas_nacional) repartido con la participacion de cada provincia en la
    recaudacion del monotributo (ARCA, 2014-2024), calibrada con los conteos por provincia de ANSES
    (mayo de 2023 y 2024): participacion = recaudacion_p x f_p, con f_p = conteo / recaudacion (promedio
    2023-2024), normalizada. Antes de 2014 se usa la participacion de 2014; en 2025-2026, los conteos."""
    nac = monotributistas_nacional()
    R = monotributo_recaudacion().pivot(index="prov", columns="anio", values="mono_recaud")
    R = R / R.sum()
    C = aportantes_por_regimen().pivot(index="prov", columns="anio", values="monotributo")
    C = C / C.sum()
    f = ((C[2023] / R[2023]) + (C[2024] / R[2024])) / 2
    out = []
    for a, tot in nac.items():
        if a in C.columns and a >= 2025:
            sh = C[a]
        else:
            sh = R[min(max(a, R.columns.min()), R.columns.max())] * f
            sh = sh / sh.sum()
        out += [(p, int(a), tot * sh[p]) for p in PROVS]
    return pd.DataFrame(out, columns=["prov", "anio", "monotributistas"])


def poblacion_extendida(desde=2003):
    """Poblacion por provincia desde `desde`: proyecciones INDEC 2010-2040 y, antes de 2010, extrapolacion
    hacia atras con la tasa de crecimiento anual 2010-2015 de cada provincia."""
    P = poblacion()
    ext = []
    for pr, g in P.groupby("prov"):
        g = g.set_index("anio").poblacion
        tasa = (g[2015] / g[2010]) ** (1 / 5)
        ext += [(pr, a, g[2010] / tasa ** (2010 - a)) for a in range(desde, 2010)]
    return pd.concat([P, pd.DataFrame(ext, columns=P.columns)]).set_index(["prov", "anio"]).poblacion


_MONO = {}


VARS_INSCRIPCION_CAT = ["rama", "AGLOMERADO", "lugar", "PP04C", "PP05C_1", "PP05C_2", "PP05C_3", "PP05E", "PP05H",
                        "cno_caracter", "cno_jerarquia", "cno_tecnologia", "cno_calif", "NIVEL_ED", "CH04", "CH07",
                        "CH15"]
VARS_INSCRIPCION_NUM = ["pct", "horas", "edad"]


def features_inscripcion(df, pct):
    """Variables del modelo de inscripcion de los cuentapropistas (script 30), armonizadas 2004-2026.
    No incluye hijos ni composicion del hogar (son el tratamiento) ni ingresos por subsidios.
    pct: percentil de P21 dentro de la provincia (CABA y Buenos Aires juntas) y el trimestre.
    PP04G (lugar de trabajo): desde 2024 el codigo 1 (local, oficina, taller) se abre en 11, 12 y 13."""
    X = pd.DataFrame(index=df.index)
    X["pct"] = pct
    h = pd.to_numeric(df.PP3E_TOT, errors="coerce")
    X["horas"] = h.where(h.between(0, 140))
    X["edad"] = df.CH06
    X["rama"] = df.rama.fillna("sin dato")
    lugar = pd.to_numeric(df.PP04G, errors="coerce").replace({11: 1, 12: 1, 13: 1})
    X["lugar"] = lugar
    cno = pd.to_numeric(df.PP04D_COD, errors="coerce")
    X["cno_caracter"] = cno // 1000
    X["cno_jerarquia"] = (cno // 100) % 10
    X["cno_tecnologia"] = (cno // 10) % 10
    X["cno_calif"] = cno % 10
    for c in ["AGLOMERADO", "PP04C", "PP05C_1", "PP05C_2", "PP05C_3", "PP05E", "PP05H", "NIVEL_ED", "CH04", "CH07",
              "CH15"]:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    # codigos como texto entero ("1", no "1.0"): las bases Stata y las de texto traen tipos distintos
    for c in VARS_INSCRIPCION_CAT:
        if c != "rama":
            v = pd.to_numeric(X[c], errors="coerce")
            X[c] = np.where(v.isna(), "nan", v.fillna(-1).round().astype(int).astype(str))
    X["rama"] = X["rama"].astype(str)
    return X[VARS_INSCRIPCION_NUM + VARS_INSCRIPCION_CAT]


class ModeloInscripcion:
    """Envoltura de un modelo de inscripcion (script 31): recibe las columnas de features_inscripcion y agrega
    las imputaciones de horas y edad que usan los modelos que no aceptan faltantes."""
    def __init__(self, modelo, columnas, medianas):
        self.modelo, self.columnas, self.medianas = modelo, columnas, medianas

    def predict_proba(self, X):
        X = X.copy()
        for c, v in self.medianas.items():
            X[c + "_f"] = X[c].fillna(v)
        return self.modelo.predict_proba(X[self.columnas])


def percentil_ponderado(x, w):
    """Percentil (0-1) de cada valor de x en su distribucion ponderada por w (punto medio del escalon)."""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    tot = cw[-1]
    p = np.empty(len(x))
    p[o] = (cw - w[o] / 2) / tot
    return p


def _formal_calibrada(df, y, q):
    """Formalidad calibrada con la cantidad de monotributistas de cada provincia (ver cargar_eph).
    Monotributistas del trimestre: interpolacion lineal entre diciembre de y-1 y diciembre de y (mes central
    del trimestre). La EPH cubre aglomerados: la tasa de cuentapropistas por habitante de los aglomerados se
    aplica a la poblacion de la provincia. s_p = monotributistas / cuentapropistas estimados (tope 1); son
    formales los cuentapropistas de mayor P21 hasta acumular la fraccion s_p del peso de los cuentapropistas
    con P21 > 0 (los que no declaran ingreso quedan informales, como en Garganta y Gasparini).
    Asalariados formales: con descuento jubilatorio (PP07H = 1), privados o publicos de cualquier caja.
    CABA y Buenos Aires se calibran juntas (domicilio fiscal en CABA de residentes del conurbano).
    Variante CALIB_PP07I=1: los asalariados que aportan por si mismos (PP07I = 1, facturan) cuentan como
    formales y se descuentan del cupo de monotributistas.
    Variante CALIB_RAMA=1: el cupo provincial se llena por orden de la propension a estar inscripto estimada en
    2024-2026 con PP05I (logit por rama sobre el percentil de P21 dentro de la provincia y el trimestre;
    data/calib_rama/coeficientes.csv, script 29) en lugar de por P21 solo.
    Variante CALIB_ML=1: el orden sale de un modelo de gradient boosting con todas las variables armonizadas
    (features_inscripcion; data/calib_ml/modelo.joblib, script 30)."""
    if not _MONO:
        M = monotributistas_provincia().set_index(["prov", "anio"]).monotributistas
        _MONO["m"], _MONO["pob"] = M, poblacion_extendida()
    M, POB = _MONO["m"], _MONO["pob"]
    con_pp07i = os.environ.get("CALIB_PP07I", "0") == "1"
    w_mes = (3 * q - 1) / 12
    ocup = df.ESTADO == 1
    cp = (ocup & (df.CAT_OCUP == 2)).to_numpy()
    pp07i = (ocup & (df.CAT_OCUP == 3) & (df.PP07H != 1) & (df.PP07I == 1)).to_numpy()
    formal = (ocup & (df.CAT_OCUP == 3) & (df.PP07H == 1)).to_numpy().astype(int).copy()
    if con_pp07i:
        formal[pp07i] = 1
    umbral = np.full(len(df), np.nan)
    s_out = np.full(len(df), np.nan)
    prov = df.AGLOMERADO.map(AGLO_PROV)
    mercado = prov.replace({"caba": "buenos aires"})
    w = df.PONDERA.fillna(0).to_numpy()
    p21 = df.P21.to_numpy()
    for mk in mercado.dropna().unique():
        provs = ["buenos aires", "caba"] if mk == "buenos aires" else [mk]
        mono = n_cp = n_i = 0.0
        for pr in provs:
            ep = (prov == pr).to_numpy()
            pob_aglo = w[ep].sum()
            if pob_aglo <= 0 or (pr, y) not in M.index:
                continue
            mono += M[(pr, y - 1)] * (1 - w_mes) + M[(pr, y)] * w_mes if (pr, y - 1) in M.index else M[(pr, y)]
            esc = POB[(pr, y)] / pob_aglo
            n_cp += w[ep & cp].sum() * esc
            n_i += w[ep & pp07i].sum() * esc
        cupo = mono - n_i if con_pp07i else mono
        s = float(np.clip(cupo / n_cp, 0, 1)) if n_cp > 0 else 0.0
        en = (mercado == mk).to_numpy()
        s_out[en] = s
        val = en & cp & (p21 > 0)
        if not val.any() or s <= 0:
            continue
        idx = np.where(val)[0]
        if os.environ.get("CALIB_ML", "0") == "1":
            if "ml" not in _MONO:
                import joblib
                _MONO["ml"] = joblib.load(os.path.join(DATA, "calib_ml", "modelo.joblib"))
            pct = percentil_ponderado(p21[idx], w[idx])
            score = _MONO["ml"].predict_proba(features_inscripcion(df.iloc[idx], pct))[:, 1]
            orden = idx[np.lexsort((-p21[idx], -score))]
        elif os.environ.get("CALIB_RAMA", "0") == "1":
            if "coef" not in _MONO:
                _MONO["coef"] = pd.read_csv(os.path.join(DATA, "calib_rama", "coeficientes.csv")).set_index("rama")
            C = _MONO["coef"]
            pct = percentil_ponderado(p21[idx], w[idx])
            rr = df.rama.to_numpy()[idx]
            rr = np.where(pd.Series(rr).isin(C.index), rr, "otros")
            score = C.loc[rr, "a"].to_numpy() + C.loc[rr, "b"].to_numpy() * pct
            orden = idx[np.lexsort((-p21[idx], -score))]
        else:
            orden = idx[np.argsort(-p21[idx], kind="stable")]
        cw = np.cumsum(w[orden]) / w[orden].sum()
        k = int(np.searchsorted(cw, s, side="right"))   # los de mayor ingreso hasta acumular la fraccion s
        formal[orden[:k]] = 1
        umbral[en] = p21[orden[k - 1]] if k > 0 else np.inf
    return formal, umbral, s_out


RAMAS = ["agro y mineria", "industria", "construccion", "comercio", "hoteles y restaurantes",
         "transporte", "servicios a empresas y financieros", "publico, educacion y salud",
         "servicios personales y reparaciones", "servicio domestico", "otros"]


def rama_comun(cod, nuevo):
    """Rama de actividad comun a los dos clasificadores de la EPH, por division (dos primeros digitos).
    Anterior (hasta 2011, tipo CIIU Rev. 3): 01-14 agro y mineria, 15-37 industria, 40-41 electricidad y agua,
    45 construccion, 50-53 comercio, 55 hoteles y restaurantes, 60-64 transporte y comunicaciones, 65-74 servicios
    a empresas y financieros, 75/80/85 publico, educacion y salud, 90-93 servicios personales, 95 servicio
    domestico. CAES-MERCOSUR 1.0 (2012 en adelante): 01-09 agro y mineria, 10-33 industria, 35-39 electricidad,
    agua y residuos, 40-43 construccion, 45-48 comercio, 49-53 transporte, 55-56 alojamiento y comida, 58-83
    servicios a empresas, financieros, inmobiliarios y de comunicacion, 84-88 publico, educacion y salud, 90-96
    servicios personales, recreativos y reparaciones, 97-98 servicio domestico."""
    d = (pd.to_numeric(cod, errors="coerce") // 100)
    if nuevo:
        cortes = [(1, 9, 0), (10, 33, 1), (35, 39, 10), (40, 43, 2), (45, 48, 3), (49, 53, 5), (55, 56, 4), (58, 83, 6),
                  (84, 88, 7), (90, 96, 8), (97, 98, 9)]
    else:
        cortes = [(1, 14, 0), (15, 37, 1), (40, 41, 10), (45, 45, 2), (50, 53, 3), (55, 55, 4), (60, 64, 5),
                  (65, 74, 6), (75, 75, 7), (80, 80, 7), (85, 85, 7), (90, 93, 8), (95, 95, 9)]
    out = pd.Series(np.nan, index=cod.index, dtype=object)
    for a, b, k in cortes:
        out[d.between(a, b)] = RAMAS[k]
    out[d.notna() & out.isna()] = "otros"
    return out


def cargar_eph(y, q):
    """Base individual de la EPH continua con variables derivadas a nivel persona y hogar.

    formal  = ocupado con descuento jubilatorio (PP07H) o que aporta por si mismo (PP07I):
              definicion legal de empleo registrado, la misma en 2005-2011 y 2019-2026.
    """
    if (y, q) in _cache:
        return _cache[(y, q)]
    ruta = _archivo_eph(y, q)
    zf = zipfile.ZipFile(ruta)
    if ruta.endswith("_dta.zip"):
        n = [x for x in zf.namelist() if x.lower().startswith("individual")][0]
        df = pd.read_stata(zf.open(n), convert_categoricals=False)
    else:
        n = [x for x in zf.namelist() if "individual" in x.lower() and x.lower().endswith(".txt")][0]
        df = pd.read_csv(zf.open(n), sep=";", decimal=",", low_memory=False, encoding="latin-1")
    df.columns = [c.upper().strip() for c in df.columns]
    # Desde 2024T1 las bases traen los ingresos no laborales desagregados (V2_01..03, V5_01..03) en lugar de
    # V2_M y V5_M: se reconstruyen los totales para mantener la serie.
    for tot, partes in (("V2_M", ("V2_01_M", "V2_02_M", "V2_03_M")), ("V5_M", ("V5_01_M", "V5_02_M", "V5_03_M"))):
        if tot not in df.columns and all(p_ in df.columns for p_ in partes):
            df[tot] = sum(pd.to_numeric(df[p_], errors="coerce").clip(lower=0).fillna(0) for p_ in partes)
    # rama de actividad: hasta 2011 PP04B_COD en CAES-MERCOSUR (divisiones tipo CIIU Rev. 3); 2012-2015 en
    # PP04B_CAES (CAES-MERCOSUR 1.0, con PP04B_COD vacia); desde 2016 PP04B_COD en CAES-MERCOSUR 1.0
    caes_nuevo = y >= 2016
    if "PP04B_CAES" in df.columns and ("PP04B_COD" not in df.columns
                                       or pd.to_numeric(df["PP04B_COD"], errors="coerce").notna().sum() == 0):
        df["PP04B_COD"] = df["PP04B_CAES"]
        caes_nuevo = True
    df = df.reindex(columns=COLS_EPH)
    df["CODUSU"] = df["CODUSU"].astype(str).str.strip()
    for c in COLS_EPH[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["rama"] = rama_comun(df.PP04B_COD, caes_nuevo)
    df["hid"] = df.CODUSU + "_" + df.NRO_HOGAR.fillna(0).astype(int).astype(str)
    df["pid"] = df.hid + "_" + df.COMPONENTE.fillna(0).astype(int).astype(str)
    ocup = df.ESTADO == 1
    df["formal"] = (ocup & ((df.PP07H == 1) | (df.PP07I == 1))).astype(int)
    grande = df.PP04C.between(6, 12) | df.PP04C99.isin([2, 3])
    # definicion "productiva" (SEDLAC/CEDLAS): asalariado de empresa > 5 o del sector publico, o patron de empresa > 5
    df["formal_priv"] = (df.formal.astype(bool) & (df.PP04A == 2)).astype(int)     # registrado en el sector privado
    # registro = asalariado con descuento jubilatorio o independiente que aporta como monotributista o autonomo
    # (PP05I = 1 o 3; solo desde 2024T1). El monotributo social (PP05I = 2) se marca aparte.
    indep = ocup & df.CAT_OCUP.isin([1, 2])
    df["registro"] = np.where(df.PP05I.notna().any(),
                              (ocup & (((df.CAT_OCUP == 3) & (df.PP07H == 1)) | (indep & df.PP05I.isin([1, 3])))),
                              np.nan)
    df["monotributo_social"] = np.where(df.PP05I.notna().any(), (indep & (df.PP05I == 2)), np.nan)
    df["cobra_auh"] = np.where(df.V5_01_M.notna().any(), (df.V5_01_M > 0), np.nan)          # incluye Tarjeta Alimentar
    df["cobra_otra_pension"] = np.where(df.V2_03_M.notna().any(), (df.V2_03_M > 0), np.nan)  # discapacidad, PUAM, etc.
    # definicion de Garganta y Gasparini: asalariado con descuento jubilatorio o cuentapropista con P21 > umbral
    # Fuera de 2005-2011 el umbral se aproxima por su posicion en la distribucion: en 2010-2011 dejaba por
    # debajo, en promedio, al 25,5% de los ocupados con ingreso (P21 > 0, ponderado con PONDERA).
    u = UMBRAL_CP.get((y, q), np.nan)
    if u != u:
        o = df[ocup & (df.P21 > 0)].sort_values("P21")
        cw = o.PONDERA.cumsum() / o.PONDERA.sum()
        u = float(o.P21.values[np.searchsorted(cw.values, PCTL_UMBRAL_CP)])
    df["umbral_cp"] = u
    df["formal_gg"] = (ocup & (((df.CAT_OCUP == 3) & (df.PP07H == 1))
                               | ((df.CAT_OCUP == 2) & (df.P21 > u)))).astype(int)
    # definicion calibrada con monotributistas: asalariado con descuento jubilatorio (privado o publico,
    # cualquier caja) o cuentapropista entre los de mayor P21 de su provincia, hasta la cantidad de
    # monotributistas (ocupacion principal) que le corresponde a la provincia en ese trimestre.
    df["formal_calib"], df["umbral_calib"], df["s_calib"] = _formal_calibrada(df, y, q)
    if DEFINICION == "gg":                      # todos los scripts pasan a usar la definicion de los autores
        df["formal_legal"] = df.formal
        df["formal"] = df.formal_gg
    elif DEFINICION == "calib":
        df["formal_legal"] = df.formal
        df["formal"] = df.formal_calib
    df["formal_prod"] = (ocup & (((df.CAT_OCUP == 3) & (grande | (df.PP04A == 1)))
                                 | ((df.CAT_OCUP == 1) & grande))).astype(int)
    g = df.groupby("hid")
    df["hh_formal"] = g.formal.transform("max")
    df["hh_formal_prod"] = g.formal_prod.transform("max")
    df["hh_formal_gg"] = g.formal_gg.transform("max")
    df["hh_formal_calib"] = g.formal_calib.transform("max")
    df["n_kids"] = g.CH06.transform(lambda s: (s < 18).sum())
    df["hh_size"] = g.COMPONENTE.transform("count")
    df["hh_pension"] = g.V2_M.transform(lambda s: (s.fillna(0) > 0).max()).astype(int)
    df["edad_menor_hijo"] = df.CH06.where(df.CH03 == 3).groupby(df.hid).transform("min")
    df["edad_menor"] = g.CH06.transform("min")
    df["prov"] = df.AGLOMERADO.map(AGLO_PROV)
    _cache[(y, q)] = df
    return df


def panel_eph(y, q, informal="formal", resultado="formal", decil_max=3):
    """Panel (y, q) -> (y+1, q): personas de 18-70 anios, desocupadas o informales, en hogares sin
    miembros formales, deciles 1-3 de IPCF y sin educacion superior (muestra de Garganta y Gasparini).
    La persona se empareja por hogar y componente y se exige mismo sexo y edad coherente."""
    a = cargar_eph(y, q)
    b = cargar_eph(y + 1, q)
    if DEFINICION in ("gg", "calib"):          # los autores excluyen a los patrones
        a = a[a.CAT_OCUP != 1]
    a = a[a.CH06.between(18, 70) & a.ESTADO.isin([1, 2]) & (a[informal] == 0) & (a["hh_" + informal] == 0)
          & a.DECCFR.between(1, decil_max) & a.NIVEL_ED.isin([1, 2, 3, 4, 7])]
    cols_b = list(dict.fromkeys(["pid", "CH04", "CH06", "ESTADO", "CAT_OCUP", "formal", "formal_prod", resultado]))
    m = a.merge(b[cols_b], on="pid", suffixes=("", "_1"))
    m = m[(m.CH04 == m.CH04_1) & (m.CH06_1 - m.CH06).between(0, 2)].copy()
    m["y"] = m[resultado + "_1"]
    m["sale_inactivo"] = (m.ESTADO_1 == 3).astype(int)
    m["anio"] = y
    m["q"] = q
    m["treat"] = (m.n_kids > 0).astype(int)
    m["age"] = m.CH06
    m["age2"] = m.age ** 2
    m["male"] = (m.CH04 == 1).astype(int)
    m["married"] = m.CH07.isin([1, 2]).astype(int)
    m["jefe"] = (m.CH03 == 1).astype(int)
    m["unemp"] = (m.ESTADO == 2).astype(int)
    m["sector"] = (m.PP04B_COD // 100).fillna(-1).astype(int)
    for c in ["NIVEL_ED", "PP04C", "REGION"]:
        m[c] = m[c].fillna(-1).astype(int)
    return m


def panel_anual_primer_semestre(anios, **kw):
    """Paneles anuales del primer semestre (T1 y T2), con UNA observacion por persona y panel,
    como en Garganta y Gasparini (2015): si la persona aparece en T1 y en T2 se usa T1."""
    frames = [panel_eph(y, q, **kw) for y in anios for q in (1, 2)]
    D = pd.concat(frames, ignore_index=True).sort_values(["anio", "q"])
    return D.drop_duplicates(["pid", "anio"], keep="first").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Estimadores con errores agrupados por hogar (microdatos)
# ---------------------------------------------------------------------------------------------
def matriz(df, cont, dums):
    X, nombres = [np.ones(len(df))], ["const"]
    for c in cont:
        X.append(df[c].values.astype(float))
        nombres.append(c)
    for c in dums:
        dv = pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True)
        for col in dv.columns:
            X.append(dv[col].values.astype(float))
            nombres.append(col)
    return np.column_stack(X), nombres


def _meat(Xu, g):
    orden = np.argsort(g, kind="stable")
    gs = g[orden]
    cortes = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    S = np.add.reduceat(Xu[orden], cortes, axis=0)
    return S.T @ S, len(cortes)


def mco(df, cont, dums=(), y="y", grupo="hid", peso=None):
    """MCO con errores CR1 agrupados. Devuelve dict nombre -> (coef, ee, p) y la matriz de varianzas.
    peso: columna de ponderadores (p. ej. PONDERA) para minimos cuadrados ponderados."""
    X, nombres = matriz(df, cont, dums)
    yv = df[y].values.astype(float)
    if peso is not None:
        sw = np.sqrt(df[peso].values.astype(float) / df[peso].mean())
        X, yv = X * sw[:, None], yv * sw
    g = pd.factorize(df[grupo])[0]
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ yv
    u = yv - X @ b
    M, G = _meat(X * u[:, None], g)
    N, K = X.shape
    V = G / (G - 1) * (N - 1) / (N - K) * XtX @ M @ XtX
    se = np.sqrt(np.diag(V))
    p = 2 * stats.t.sf(np.abs(b / se), G - 1)
    return {n: (b[i], se[i], p[i]) for i, n in enumerate(nombres)}, V, nombres


def probit(df, cont, dums=(), y="y", grupo="hid", var="treat_x_post", efecto_marginal=False):
    """Probit con errores agrupados; devuelve coeficiente, ee y p de `var`. Con efecto_marginal=True
    devuelve ademas el efecto del tratamiento sobre los tratados en la escala de probabilidad
    (Puhani 2012): promedio, entre tratados en el periodo post, de Phi(xb) - Phi(xb - b_var), con
    error estandar por metodo delta."""
    X, nombres = matriz(df, cont, dums)
    yv = df[y].values.astype(float)
    g = pd.factorize(df[grupo])[0]

    def nll(b):
        pr = np.clip(stats.norm.cdf(X @ b), 1e-10, 1 - 1e-10)
        return -np.sum(yv * np.log(pr) + (1 - yv) * np.log(1 - pr))

    def grad(b):
        xb = X @ b
        pr = np.clip(stats.norm.cdf(xb), 1e-10, 1 - 1e-10)
        return -(X * (stats.norm.pdf(xb) * (yv - pr) / (pr * (1 - pr)))[:, None]).sum(0)

    b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS").x
    xb = X @ b
    pr = np.clip(stats.norm.cdf(xb), 1e-10, 1 - 1e-10)
    phi = stats.norm.pdf(xb)
    Hinv = np.linalg.pinv((X * (phi ** 2 / (pr * (1 - pr)))[:, None]).T @ X)
    M, G = _meat(X * (phi * (yv - pr) / (pr * (1 - pr)))[:, None], g)
    V = Hinv @ M @ Hinv
    se = np.sqrt(np.diag(V))
    j = nombres.index(var)
    coef = (b[j], se[j], 2 * stats.t.sf(abs(b[j] / se[j]), G - 1))
    if not efecto_marginal:
        return coef
    sel = X[:, j] == 1
    Xs = X[sel]
    xb1 = Xs @ b
    xb0 = xb1 - b[j]
    me = np.mean(stats.norm.cdf(xb1) - stats.norm.cdf(xb0))
    grad = (stats.norm.pdf(xb1)[:, None] * Xs).mean(0) - (stats.norm.pdf(xb0)[:, None] * Xs).mean(0)
    grad[j] = np.mean(stats.norm.pdf(xb1))
    se_me = np.sqrt(grad @ V @ grad)
    return coef, (me, se_me, 2 * stats.t.sf(abs(me / se_me), G - 1))


def dprobit_gg(df, xs, y, w="PONDERA", cl="clu0", var="treat_x_post"):
    """dprobit de Stata como en Garganta y Gasparini: probit ponderado (pweights), errores agrupados (cl) y
    efecto marginal de `var` como cambio discreto de 0 a 1 evaluado en las medias ponderadas del resto.
    Devuelve (efecto marginal, ee, p, N)."""
    df = df.dropna(subset=[y] + xs + [w])
    X = np.column_stack([df[xs].values.astype(float), np.ones(len(df))])
    yv, wv = df[y].values.astype(float), df[w].values.astype(float)

    def nll(b):
        p_ = np.clip(stats.norm.cdf(X @ b), 1e-12, 1 - 1e-12)
        return -np.sum(wv * (yv * np.log(p_) + (1 - yv) * np.log(1 - p_)))

    def gr(b):
        xb = X @ b
        p_ = np.clip(stats.norm.cdf(xb), 1e-12, 1 - 1e-12)
        return -X.T @ (wv * stats.norm.pdf(xb) * (yv / p_ - (1 - yv) / (1 - p_)))

    b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=gr, method="BFGS",
                          options={"gtol": 1e-9, "maxiter": 5000}).x
    xb = X @ b
    p_ = np.clip(stats.norm.cdf(xb), 1e-12, 1 - 1e-12)
    f = stats.norm.pdf(xb)
    sc = X * (wv * f * (yv / p_ - (1 - yv) / (1 - p_)))[:, None]
    lam = f * (yv * f / p_ ** 2 + (1 - yv) * f / (1 - p_) ** 2) + xb * f * (yv / p_ - (1 - yv) / (1 - p_))
    Hi = np.linalg.pinv((X * (wv * lam)[:, None]).T @ X)
    g = pd.factorize(df[cl])[0]
    Gc = g.max() + 1
    Sc = np.zeros((Gc, X.shape[1]))
    np.add.at(Sc, g, sc)
    N, K = X.shape
    V = Hi @ (Sc.T @ Sc) @ Hi * Gc / (Gc - 1) * (N - 1) / (N - K)
    j = xs.index(var)
    xm = np.average(X, axis=0, weights=wv)
    x1, x0 = xm.copy(), xm.copy()
    x1[j], x0[j] = 1, 0
    me = stats.norm.cdf(x1 @ b) - stats.norm.cdf(x0 @ b)
    grad = stats.norm.pdf(x1 @ b) * x1 - stats.norm.pdf(x0 @ b) * x0
    se = np.sqrt(grad @ V @ grad)
    return me, se, 2 * stats.t.sf(abs(me / se), Gc - 1), len(df)


def wald(res, V, nombres, vars_):
    idx = [nombres.index(v) for v in vars_]
    th = np.array([res[v][0] for v in vars_])
    F = th @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ th / len(vars_)
    return F, stats.f.sf(F, len(vars_), 10 ** 6)


# ---------------------------------------------------------------------------------------------
# Paneles provinciales: efectos fijos de alta dimension, cluster por provincia y wild bootstrap
# ---------------------------------------------------------------------------------------------
def demean(M, fes, tol=1e-11, maxit=5000, w=None):
    """Quita los efectos fijos por proyecciones alternadas (medias ponderadas si se pasa w)."""
    M = M.astype(float).copy()
    w = np.ones(len(M)) if w is None else np.asarray(w, float)
    codes = [pd.factorize(f)[0] for f in fes]
    for _ in range(maxit):
        old = M.copy()
        for c in codes:
            n = np.bincount(c, weights=w)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(c, weights=w * M[:, j]) / n)[c]
        if np.max(np.abs(M - old)) < tol:
            break
    return M


def _cr1(X, u, g, bread):
    M, G = _meat(X * u[:, None], g)
    n, p = X.shape
    return G / (G - 1) * (n - 1) / (n - p) * bread @ M @ bread


def mco_fe(df, y, xvars, fes, reportar, boot=True, semilla=2026, peso=None):
    """MCO con efectos fijos (proyeccion alternada), errores agrupados por provincia y p-valor de
    wild cluster bootstrap-t con el nulo impuesto (pesos Rademacher), adecuado con pocos clusters.
    peso: nombre de una columna para estimar por minimos cuadrados ponderados (p. ej. poblacion)."""
    rng = np.random.default_rng(semilla)
    w = None if peso is None else df[peso].values.astype(float) / df[peso].mean()
    M = demean(np.column_stack([df[y].values] + [df[v].values for v in xvars]), [df[f].values for f in fes], w=w)
    if w is not None:
        M = M * np.sqrt(w)[:, None]
    yt, X = M[:, 0], M[:, 1:]
    g = pd.factorize(df["prov"])[0]
    G = len(np.unique(g))
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ yt
    se = np.sqrt(np.diag(_cr1(X, yt - X @ b, g, XtX)))
    p = 2 * stats.t.sf(np.abs(b / se), G - 1)
    filas = []
    for v in reportar:
        j = xvars.index(v)
        pw = np.nan
        if boot:
            otros = [k for k in range(X.shape[1]) if k != j]
            if otros:
                Xr = X[:, otros]
                br = np.linalg.lstsq(Xr, yt, rcond=None)[0]
                fit_r, u_r = Xr @ br, yt - Xr @ br
            else:
                fit_r, u_r = np.zeros_like(yt), yt
            t0, cnt = b[j] / se[j], 0
            for _ in range(N_BOOT):
                ys = fit_r + u_r * rng.choice([-1.0, 1.0], size=G)[g]
                bs = XtX @ X.T @ ys
                cnt += abs(bs[j] / np.sqrt(_cr1(X, ys - X @ bs, g, XtX)[j, j])) >= abs(t0)
            pw = (cnt + 1) / (N_BOOT + 1)
        filas.append([v, b[j], se[j], p[j], pw])
    return pd.DataFrame(filas, columns=["variable", "coef", "ee_cluster_prov", "p_cluster", "p_wild"]), len(df), G


# ---------------------------------------------------------------------------------------------
# Datos provinciales
# ---------------------------------------------------------------------------------------------
def _trim(s):
    m = re.search(r"(\d)\s*[º°o]?\s*Trim\s*(\d{4})", str(s))
    return (int(m.group(2)), int(m.group(1))) if m else None


def oede_trimestral():
    """Empleo asalariado registrado privado (OEDE/SIPA) por jurisdiccion y trimestre, total y sin
    construccion (seccion F). GBA y resto de Buenos Aires se suman."""
    f = os.path.join(DATA, "oede", "provinciales_serie_empleo_trimestral_2dig.xlsx")
    reg = []
    for s in pd.ExcelFile(f).sheet_names:
        if s in ("Carátula", "Indice", "Descriptores de actividad"):
            continue
        d = pd.read_excel(f, sheet_name=s, header=None)
        hdr = d.loc[3]
        tot = d[d[1].astype(str).str.strip().str.upper() == "TOTAL"].iloc[0]
        cons = d[d[0].astype(str).str.strip() == "F"]
        for c in d.columns:
            t = _trim(hdr[c])
            if t:
                fv = pd.to_numeric(cons[c].iloc[0], errors="coerce") if len(cons) else np.nan
                reg.append((norm_prov(s), t[0], t[1], pd.to_numeric(tot[c], errors="coerce"), fv))
    OE = pd.DataFrame(reg, columns=["prov", "anio", "trim", "empleo", "construccion"]).groupby(
        ["prov", "anio", "trim"], as_index=False).sum(min_count=1)
    OE["empleo_sin_constr"] = OE.empleo - OE.construccion
    assert set(OE.prov) == set(PROVS)
    return OE


def cobertura_auh():
    """Titulares de AUH / (AUH + relacion de dependencia + monotributo), BESS por jurisdiccion, cuadro 5.9."""
    d = pd.read_excel(os.path.join(DATA, "bess", "boletin_provincias_aaff_2026.xlsx"), sheet_name="5.9",
                      header=None)
    periodo = str(d.iloc[0, 0]).split(".")[-1].strip()
    d = d.iloc[7:31, [0, 2, 3, 5]]
    d.columns = ["prov", "rd", "mono", "auh"]
    d["prov"] = d.prov.map(norm_prov)
    d = d[d.prov.isin(PROVS)].set_index("prov").astype(float)
    s = (d.auh / (d.auh + d.rd + d.mono)).rename("cobertura_auh")
    s.attrs["periodo"] = periodo
    return s


def titulares_auh(anio=2026):
    """Titulares de AUH por jurisdiccion (BESS por jurisdiccion, cuadro 5.9). 2026: mayo de 2026 (edicion
    vigente); 2024: mayo de 2024 (edicion anterior, recuperada del archivo de Internet)."""
    f = os.path.join(DATA, "bess", "boletin_provincias_aaff_%d.xlsx" % anio)
    hoja = [h for h in pd.ExcelFile(f).sheet_names if h.startswith("5.9")][0]
    d = pd.read_excel(f, sheet_name=hoja, header=None)
    d = d.iloc[7:31, [0, 5]]
    d.columns = ["prov", "auh"]
    d["prov"] = d.prov.map(norm_prov)
    return d[d.prov.isin(PROVS)].set_index("prov").auh.astype(float).rename("titulares_auh")


def ingreso_relativo_eph(anios=(2019, 2021, 2022, 2023)):
    """IPCF medio de cada jurisdiccion relativo a la media nacional (bases de hogares, ponderador
    PONDIH x IX_TOT), promedio de T1 y T2 de los anios indicados."""
    rel = []
    for y in anios:
        for q in (1, 2):
            zf = zipfile.ZipFile(_archivo_eph(y, q))
            n = [f for f in zf.namelist() if "hogar" in f.lower() and f.lower().endswith(".txt")][0]
            h = pd.read_csv(zf.open(n), sep=";", decimal=",", low_memory=False, encoding="latin-1")
            h.columns = [c.upper() for c in h.columns]
            h = h[["AGLOMERADO", "IPCF", "PONDIH", "IX_TOT"]].apply(pd.to_numeric, errors="coerce").dropna()
            h = h[h.PONDIH > 0]
            h["w"] = h.PONDIH * h.IX_TOT
            h["prov"] = h.AGLOMERADO.map(AGLO_PROV)
            nac = np.average(h.IPCF, weights=h.w)
            rel.append(h.groupby("prov").apply(lambda x: np.average(x.IPCF, weights=x.w) / nac))
    return pd.concat(rel, axis=1).mean(axis=1).rename("ingreso_relativo")


def pnc_invalidez():
    """PNC por invalidez por jurisdiccion, promedio anual 2001-2025 (BESS jurisdicciones, cuadro 3.6)."""
    d = pd.read_excel(os.path.join(DATA, "bess", "boletin_provincias_pnc_2026.xlsx"), sheet_name="3.6", header=None)
    anios = d.loc[4]
    filas = []
    for _, r in d.iloc[5:31].iterrows():
        pr = norm_prov(r[0])
        if pr in PROVS:
            for c in d.columns[1:]:
                a = pd.to_numeric(anios[c], errors="coerce")
                if pd.notna(a) and 2001 <= a <= 2025:
                    filas.append((pr, int(a), float(r[c])))
    return pd.DataFrame(filas, columns=["prov", "anio", "pnc_inv"])


def aportantes_por_regimen():
    """Aportantes por regimen y jurisdiccion, mayo de 2023 a 2026 (BESS por jurisdiccion, cuadro 1.1; las
    ediciones 2023-2025 se recuperaron del sitio y del archivo de Internet). Columnas: dependientes del sector
    publico nacional y provincial, privados (regimen general), casas particulares, autonomos, monotributo
    (con aporte al SIPA), monotributo social y regimenes provinciales."""
    cols = ["pub_nac", "pub_prov", "priv_general", "casas_part", "autonomos", "monotributo", "monotributo_social",
            "reg_prov"]
    out = []
    for anio in (2023, 2024, 2025, 2026):
        f = os.path.join(DATA, "bess", "boletin_provincias_activos_%d.xlsx" % anio)
        if not os.path.exists(f):
            continue
        d = pd.read_excel(f, sheet_name=[h for h in pd.ExcelFile(f).sheet_names if h.startswith("1.1")][0], header=None)
        for _, r in d.iterrows():
            pr = norm_prov(r[1]) if isinstance(r[1], str) else None
            if pr in PROVS:
                out.append([pr, anio] + [pd.to_numeric(r[c], errors="coerce") for c in (3, 4, 5, 6, 7, 8, 9, 11)])
    A = pd.DataFrame(out, columns=["prov", "anio"] + cols)
    assert A.groupby("anio").prov.nunique().min() == 24
    return A


def monotributo_recaudacion():
    """Recaudacion del componente impositivo del monotributo por jurisdiccion (ARCA, Anuario de Estadisticas
    Tributarias, cuadros 1.3.2.1 y 1.3.2.2; millones de pesos corrientes; 2014-2024). Los anuarios no publican
    la cantidad de monotributistas por provincia: esta serie es una aproximacion, valida en logaritmos con
    efectos fijos de anio (las subas nacionales de las cuotas son comunes a todas las provincias)."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, "arca", "20*1.3.2.*.xls"))):
        d = pd.read_excel(f, header=None)
        anio = int(re.search(r"A\u00f1o\s*(\d{4})", " ".join(str(v) for v in d.iloc[:6].values.ravel())).group(1))
        cm = next(c for i in range(12) for c in d.columns if "MONOTRIBUTO" in str(d.iat[i, c]).upper())
        for _, r in d.iterrows():
            pr = norm_prov(re.sub(r"\s*\d/\s*$", "", r[1])) if isinstance(r[1], str) else None
            pr = "caba" if pr == "ciudad de buenos aires" else pr
            if pr in PROVS:
                out.append((pr, anio, float(r[cm])))
    M = pd.DataFrame(out, columns=["prov", "anio", "mono_recaud"]).drop_duplicates(["prov", "anio"])
    assert M.groupby("anio").prov.nunique().min() == 24
    return M


def aportantes_privados():
    """Aportantes a la ANSES en relacion de dependencia del sector privado, promedio anual (cuadro 1.4)."""
    d = pd.read_excel(os.path.join(DATA, "bess", "boletin_provincias_activos_2026.xlsx"), sheet_name="1.4", header=None)
    nombres = d.loc[5]
    filas = d[pd.to_numeric(d[0], errors="coerce").between(1994, 2025)]
    out = [(norm_prov(nombres[c]), int(r[0]), float(r[c])) for c in d.columns[2:]
           if norm_prov(nombres[c]) in PROVS for _, r in filas.iterrows()]
    return pd.DataFrame(out, columns=["prov", "anio", "aportantes"])


def poblacion():
    """Proyecciones de poblacion INDEC 2010-2040 por jurisdiccion (1 de julio)."""
    out = []
    f = os.path.join(DATA, "poblacion", "c1_proyecciones_prov_2010_2040.xls")
    for hoja, df in pd.read_excel(f, sheet_name=None, header=None).items():
        pr = norm_prov(hoja)
        if pr in PROVS:
            df = df[pd.to_numeric(df[0], errors="coerce").between(2010, 2040)]
            out += [(pr, int(r[0]), float(r[1])) for _, r in df.iterrows()]
    return pd.DataFrame(out, columns=["prov", "anio", "poblacion"])


def transferencias():
    """Transferencias presupuestarias de la Administracion Nacional a provincias (Presupuesto Abierto,
    inciso 5, partidas 5.7 corrientes y 5.8 capital, devengado, millones de pesos corrientes) y
    Recursos de Origen Nacional (RON, coparticipacion y regimenes especiales)."""
    T = pd.read_csv(os.path.join(DATA, "transferencias", "tna_por_provincia.csv"))
    T["prov"] = T.provincia.map(norm_prov)
    T = T[T.prov.isin(PROVS)]
    tna = T.groupby(["prov", "anio"]).devengado_millones.sum().rename("tna")
    cap = T[T.partida_principal == 8].groupby(["prov", "anio"]).devengado_millones.sum().rename("tna_capital")
    R = pd.read_csv(os.path.join(DATA, "transferencias", "serie_ron_2003_2025.csv"), sep=None, engine="python",
                    encoding="latin-1")
    R["monto"] = pd.to_numeric(R.monto.astype(str).str.replace(".", "", regex=False).str.replace(",", "."),
                               errors="coerce")
    R["prov"] = R.provincia.map(norm_prov)
    ron = R[R.prov.isin(PROVS)].groupby(["prov", "ano"]).monto.sum().rename("ron")
    ron.index.names = ["prov", "anio"]
    return pd.concat([tna, cap, ron], axis=1).reset_index()


def monto_auh():
    """Monto mensual de la AUH por hijo, promedio anual (datos.gob.ar, serie 165.1_AAUH_0_0_3)."""
    return pd.read_csv(os.path.join(DATA, "auh", "monto_auh_anual.csv")).set_index("anio").monto_auh_promedio_anual


def exposicion_eph(anios=(2022, 2023)):
    """Exposicion provincial PREVIA a la duplicacion, construida con la EPH: proporcion de menores de 18
    que viven en hogares sin ningun miembro con empleo registrado (potenciales titulares de AUH),
    ponderada con PONDERA, promedio de T1 y T2 de los anios indicados."""
    out = []
    for y in anios:
        for q in (1, 2):
            d = cargar_eph(y, q)
            k = d[(d.CH06 < 18) & d.prov.notna()]
            out.append(k.groupby("prov").apply(lambda x: np.average(x.hh_formal == 0, weights=x.PONDERA)))
    return pd.concat(out, axis=1).mean(axis=1).rename("menores_en_hogares_informales")


def empleo_publico_provincial():
    """Planta ocupada de la Administracion Publica No Financiera de cada provincia (Subsecretaria de
    Coordinacion Fiscal Provincial). Desde 2017 se computan solo cargos ocupados con remuneracion, por eso
    la serie se usa a partir de ese anio (hay cambios metodologicos en 2005 y 2017)."""
    d = pd.read_excel(os.path.join(DATA, "empleo_publico", "planta_ocupada.xlsx"), header=None)
    anios = d.loc[3]
    out = []
    for _, r in d.iloc[4:28].iterrows():
        pr = norm_prov(r[0])
        if pr in PROVS:
            for c in d.columns[1:]:
                a = pd.to_numeric(anios[c], errors="coerce")
                v = pd.to_numeric(r[c], errors="coerce")
                if pd.notna(a) and pd.notna(v):
                    out.append((pr, int(a), float(v)))
    E = pd.DataFrame(out, columns=["prov", "anio", "empleo_publico_prov"])
    assert E.prov.nunique() == 24, set(PROVS) - set(E.prov)
    return E


REGION_PROV = {**{p: "NOA" for p in ("jujuy", "salta", "tucuman", "catamarca", "la rioja", "santiago del estero")},
               **{p: "NEA" for p in ("corrientes", "chaco", "formosa", "misiones")},
               **{p: "Cuyo" for p in ("mendoza", "san juan", "san luis")},
               **{p: "Pampeana" for p in ("caba", "buenos aires", "cordoba", "santa fe", "entre rios", "la pampa")},
               **{p: "Patagonia" for p in ("neuquen", "rio negro", "chubut", "santa cruz", "tierra del fuego")}}


def vab_cepal():
    """Valor agregado bruto a precios basicos por jurisdiccion y 52 ramas, millones de pesos de 2004,
    2004-2024 (CEPAL y Ministerio de Economia, Desagregacion provincial del VAB, base 2004, act. 2024).
    Devuelve formato largo: prov, anio, rama, vab."""
    f = os.path.join(DATA, "cepal", "Jurisdiccion_52sectores.xlsx")
    out = []
    for hoja, d in pd.read_excel(f, sheet_name=None, header=None).items():
        pr = norm_prov(hoja.replace("_", " ").replace("Ciudad de Buenos Aires", "caba"))
        if pr not in PROVS:
            continue
        anios = [int(str(a)[:4]) if pd.notna(a) else None for a in d.iloc[5, 2:]]
        for _, r in d.iloc[6:].iterrows():
            rama = r[1]
            if not isinstance(rama, str) or rama.startswith("(") or rama.startswith("VAB"):
                continue
            for a, v in zip(anios, r.iloc[2:]):
                if a and pd.notna(v):
                    out.append((pr, a, rama.strip(), float(v)))
    V = pd.DataFrame(out, columns=["prov", "anio", "rama", "vab"])
    assert V.prov.nunique() == 24, set(PROVS) - set(V.prov)
    return V


PANDEMIA_GG = {(2019, 2)} | {(a, q) for a in (2020, 2021) for q in (1, 2)}


def paneles_gg(desde=2004, hasta=2025):
    """Paneles anuales del primer semestre (t -> t+1) con la muestra de Garganta y Gasparini y sus regresores
    (pric, seci, secc, regiones, cluster panel x region = clu0), resultados por canal (y_asal: asalariado
    registrado en t+1; y_cp: cuentapropista formal en t+1) y crecimiento del VAB provincial entre t y t+1
    (CEPAL; 2025 y 2026 con el PIB nacional: +4,4% y +2,2%). Excluye los paneles que tocan la pandemia."""
    global _cache
    frames = []
    for y in range(desde, hasta + 1):
        for q in (1, 2):
            if (y, q) in PANDEMIA_GG or not (existe_eph(y, q) and existe_eph(y + 1, q)):
                continue
            d = panel_eph(y, q)
            d["y_asal"] = ((d.CAT_OCUP_1 == 3) & (d.formal_1 == 1)).astype(int)
            d["y_cp"] = ((d.CAT_OCUP_1 == 2) & (d.formal_1 == 1)).astype(int)
            frames.append(d)
        for k in [k for k in _cache if k[0] < y]:
            del _cache[k]
    D = pd.concat(frames, ignore_index=True).sort_values(["anio", "q"])
    D = D.drop_duplicates(["pid", "anio"], keep="first").reset_index(drop=True)
    V = vab_cepal().groupby(["prov", "anio"]).vab.sum().unstack()
    V[2025] = V[2024] * 1.044
    V[2026] = V[2025] * 1.022
    G = np.log(V).diff(axis=1)
    D["crec_pbg"] = [100 * G.loc[p, a + 1] if p in G.index else np.nan for p, a in zip(D.prov, D.anio)]
    D["treat_x_crec"] = D.treat * D.crec_pbg
    D["pric"] = (D.NIVEL_ED == 2).astype(int)
    D["seci"] = (D.NIVEL_ED == 3).astype(int)
    D["secc"] = (D.NIVEL_ED == 4).astype(int)
    for r in sorted(D.REGION.unique())[1:]:
        D["reg_%d" % r] = (D.REGION == r).astype(int)
    D["clu0"] = D.anio.astype(str) + "_" + D.REGION.astype(str)
    return D


CONTROLES_GG = {"PBG": ["crec_pbg", "treat_x_crec"]}


BASE_GG = ["age", "age2", "male", "pric", "seci", "secc", "jefe", "married", "reg_40", "reg_41", "reg_42", "reg_43",
           "reg_44", "n_kids"]


def series_auh():
    """Series mensuales 2004-2026 de la AUH por hijo:
      auh          monto (datos.gob.ar, serie 165.1; 0 antes de nov-2009)
      tarjeta      Tarjeta Alimentar de una familia con un hijo (data/auh/tarjeta_alimentar_1hijo.csv)
      suaf1        asignacion por hijo del SUAF del primer tramo: igual a la AUH hasta dic-2023, la mitad desde la
                   duplicacion de ene-2024
      cociente     (AUH + Tarjeta) / SUAF del primer tramo (efecto sustitucion)
      auh_ppa      poder de compra: AUH en dolares internacionales constantes de 2021,
                   AUH_t / (PPA_consumo_2021 x IPC_t / IPC_2021) (Banco Mundial PA.NUS.PRVT.PP = 42,99; IPC
                   empalmado INDEC / San Luis 2007-2015) (efecto ingreso)"""
    meses = pd.date_range("2004-01-01", "2026-12-01", freq="MS")
    auh = pd.read_csv(os.path.join(DATA, "auh", "monto_auh_mensual.csv"), parse_dates=["indice_tiempo"]).set_index(
        "indice_tiempo").auh.reindex(meses).fillna(0)
    ta = pd.read_csv(os.path.join(DATA, "auh", "tarjeta_alimentar_1hijo.csv"))
    ta = pd.Series(ta.monto_1hijo.values, index=pd.to_datetime(ta.desde)).reindex(meses, method="ffill").fillna(0)
    suaf1 = auh.where(meses < "2024-01-01", auh / 2)
    ipc = pd.read_csv(os.path.join(DATA, "precios", "ar_inflacion_mensual_2003_2026.csv"))
    ipc = pd.Series(ipc.indice_base_nov2003_100.values, index=pd.to_datetime(ipc.periodo)).reindex(meses).ffill()
    ppa21 = pd.read_csv(os.path.join(DATA, "ppa", "ppa_anual.csv")).set_index("anio").ppa_consumo[2021]
    return pd.DataFrame({"auh": auh, "tarjeta": ta, "suaf1": suaf1,
                         "cociente": ((auh + ta) / suaf1).where(auh > 0).fillna(0),
                         "auh_ppa": auh / (ppa21 * ipc / ipc[ipc.index.year == 2021].mean())})


def promedio_panel(s, y, q):
    """Promedio de una serie mensual en los 12 meses entre las dos observaciones del panel (y, q) -> (y+1, q)."""
    ini = pd.Timestamp(y, 3 * (q - 1) + 1, 1)
    return s[(s.index >= ini) & (s.index < ini + pd.DateOffset(months=12))].mean()


def guardar(tablas, nombre):
    """Guarda un dict {hoja: DataFrame} como Excel y cada hoja como CSV en results/."""
    if DEFINICION != "legal":
        nombre = nombre + SUFIJO
    with pd.ExcelWriter(os.path.join(RES, nombre + ".xlsx")) as xw:
        for hoja, t in tablas.items():
            t.to_excel(xw, sheet_name=hoja[:31], index=False)
            t.to_csv(os.path.join(RES, "%s__%s.csv" % (nombre, hoja)), index=False)
