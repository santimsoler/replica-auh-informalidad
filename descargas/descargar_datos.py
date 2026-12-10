# -*- coding: utf-8 -*-
"""Descarga todas las fuentes del estudio en data/ (correr desde la raiz del repositorio).

    python descargas/descargar_datos.py

Fuentes:
  data/eph/             EPH continua, bases usuarias 2019-2026 (INDEC)
  data/eph_2005_2011/   EPH continua, 1er y 2do trimestre 2005-2011, formato Stata (sitio anterior INDEC)
  data/eph_2003_2015/   EPH continua, resto de los trimestres 2003-2015 (sitio anterior INDEC); 2016-2018 en data/eph
  data/cepal/           VAB provincial por 52 ramas, 2004-2024 (CEPAL y Ministerio de Economia)
  data/oede/            Empleo asalariado registrado privado por provincia (Ministerio de Trabajo, OEDE/SIPA)
  data/empleo_publico/  Planta ocupada de la administracion publica provincial (Min. de Economia, DNAP)
  data/bess/            Boletin Estadistico de la Seguridad Social por jurisdiccion (AUH, PNC, aportantes)
  data/transferencias/  Transferencias presupuestarias a provincias (Presupuesto Abierto) y RON
  data/poblacion/       Proyecciones de poblacion por provincia 2010-2040 (INDEC)

Algunos sitios del Estado rechazan conexiones desde ciertos servidores; si una descarga falla,
el script lo informa y sigue. En Google Colab funciona sin restricciones.
"""
import io
import os
import re
import zipfile

import pandas as pd
import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(RAIZ, "data")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
EPH = "https://www.indec.gob.ar/ftp/cuadros/menusuperior/eph/"
EPH_ANT = "https://sitioanterior.indec.gob.ar/ftp/cuadros/menusuperior/eph/"


def bajar(url, carpeta, nombre=None, minimo=2000, zip_=False):
    os.makedirs(os.path.join(DATA, carpeta), exist_ok=True)
    nombre = nombre or requests.utils.unquote(url.split("/")[-1].split("?")[0])
    ruta = os.path.join(DATA, carpeta, nombre)
    if os.path.exists(ruta):
        return True
    try:
        r = requests.get(url, headers=H, timeout=300)
        ok = r.status_code == 200 and len(r.content) > minimo and b"<html" not in r.content[:500].lower()
        if ok and zip_:
            ok = r.content[:2] == b"PK"
        if ok:
            open(ruta, "wb").write(r.content)
            print("OK   %s/%s" % (carpeta, nombre))
            return True
        print("NO   %s (status %s)" % (url, r.status_code))
    except Exception as e:
        print("ERR  %s: %s" % (url, e))
    return False


def links(pagina, patron):
    try:
        html = requests.get(pagina, headers=H, timeout=60).text
    except Exception as e:
        print("ERR  %s: %s" % (pagina, e))
        return []
    out = []
    for l in re.findall(r'href="([^"]+)"', html):
        if re.search(patron, l, re.I):
            out.append(("/".join(pagina.split("/")[:3]) + l) if l.startswith("/") else l)
    return sorted(set(out))


# 1) EPH 2019-2026 -------------------------------------------------------------------------------
for y in range(2019, 2027):
    for q in (1, 2, 3, 4):
        bajar(EPH + "EPH_usu_%d_Trim_%d_txt.zip" % (q, y), "eph", minimo=100000, zip_=True)

# 2) EPH 2005-2011 (muestra original de Garganta y Gasparini) ---------------------------------------
for y in range(2005, 2012):
    for q in (1, 2):
        nombre = "t%d%02d_dta.zip" % (q, y % 100)
        bajar(EPH_ANT + nombre, "eph_2005_2011", minimo=100000, zip_=True) or \
            bajar(EPH + nombre, "eph_2005_2011", minimo=100000, zip_=True)

# 2b) EPH 2003-2018 que faltan para el panel de PNC (sitio anterior hasta 2015T2; sitio actual desde 2016T2) ---
for y in range(2003, 2016):
    for q in (1, 2, 3, 4):
        if (y == 2003 and q < 3) or (y == 2015 and q > 2) or (2005 <= y <= 2011 and q <= 2):
            continue
        nombre = "t%d%02d_dta.zip" % (q, y % 100)
        bajar(EPH_ANT + nombre, "eph_2003_2015", minimo=100000, zip_=True) or \
            bajar(EPH + nombre, "eph_2003_2015", minimo=100000, zip_=True)
for y in range(2016, 2019):
    for q in (1, 2, 3, 4):
        if y == 2016 and q == 1:
            continue                                      # no publicado (emergencia estadistica)
        destino = "EPH_usu_%d_Trim_%d_txt.zip" % (q, y)
        for variante in (destino, "EPH_usu_%dTrim_%d_txt.zip" % (q, y), "EPH_usu_%d_trim_%d_txt.zip" % (q, y),
                         "EPH_usu_%d%s_Trim_%d_txt.zip" % (q, {1: "er", 2: "do", 3: "er", 4: "to"}[q], y)):
            if bajar(EPH + variante, "eph", destino, minimo=100000, zip_=True):
                break

# 3) OEDE ---------------------------------------------------------------------------------------------
for l in links("https://www.argentina.gob.ar/trabajo/estadisticas/oede-estadisticas-provinciales",
               r"provinciales_serie_empleo_trimestral_2dig.*\.xlsx?$"):
    bajar(l, "oede", "provinciales_serie_empleo_trimestral_2dig.xlsx")

# 4) BESS por jurisdiccion ------------------------------------------------------------------------------
for l in links("https://www.argentina.gob.ar/trabajo/seguridadsocial/bess",
               r"boletin_provincias_(aaff|activos|pnc)_\d{4}.*\.xlsx?$"):
    tema = re.search(r"boletin_provincias_(aaff|activos|pnc)_(\d{4})", l)
    bajar(l, "bess", "boletin_provincias_%s_%s.xlsx" % (tema.group(1), tema.group(2)))

# 4b) Empleo publico provincial (planta ocupada APNF, Direccion Nacional de Asuntos Provinciales) ------------
if not bajar("https://www.argentina.gob.ar/sites/default/files/planta_ocupada_0.xlsx", "empleo_publico",
             "planta_ocupada.xlsx"):
    print("Descargar a mano la serie 'Planta ocupada' de la seccion de ocupacion y salarios de la Direccion "
          "Nacional de Asuntos Provinciales y guardarla como data/empleo_publico/planta_ocupada.xlsx")

# 5) Transferencias presupuestarias a provincias (Presupuesto Abierto) y RON -------------------------------
agregados = []
for anio in range(2010, 2027):
    url = "https://dgsiaf-repo.mecon.gob.ar/repository/pa/datasets/%d/credito-anual-%d.zip" % (anio, anio)
    try:
        r = requests.get(url, headers=H, timeout=300)
        if not (r.status_code == 200 and r.content[:2] == b"PK"):
            print("NO   presupuesto abierto %d" % anio)
            continue
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        csv = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv) as fh:
            cab = fh.readline().decode("utf-8-sig", errors="ignore")
        sep = ";" if cab.count(";") > cab.count(",") else ","
        cols = [c.strip().strip('"').lower() for c in cab.strip().split(sep)]
        cinc = [c for c in cols if c.startswith("inciso_id")][0]
        cpri = [c for c in cols if c.startswith("principal_id")][0]
        cubi = [c for c in cols if c.startswith("ubicacion_geografica_desc")][0]
        cdev = [c for c in cols if "devengado" in c][0]
        usar = [cinc, cpri, cubi, cdev]
        df = pd.read_csv(zf.open(csv), sep=sep, encoding="utf-8-sig", low_memory=False,
                         usecols=lambda c: c.strip().strip('"').lower() in usar)
        df.columns = [c.strip().strip('"').lower() for c in df.columns]
        f = df[(pd.to_numeric(df[cinc], errors="coerce") == 5)
               & (pd.to_numeric(df[cpri], errors="coerce").isin([7, 8]))].copy()
        f[cdev] = pd.to_numeric(f[cdev].astype(str).str.replace(",", "."), errors="coerce")
        g = f.groupby([cubi, cpri])[cdev].sum().reset_index()
        g.columns = ["provincia", "partida_principal", "devengado_millones"]
        g["anio"] = anio
        agregados.append(g)
        print("OK   presupuesto abierto %d" % anio)
    except Exception as e:
        print("ERR  presupuesto abierto %d: %s" % (anio, e))
if agregados:
    os.makedirs(os.path.join(DATA, "transferencias"), exist_ok=True)
    pd.concat(agregados).to_csv(os.path.join(DATA, "transferencias", "tna_por_provincia.csv"), index=False)
bajar("https://www.argentina.gob.ar/sites/default/files/serie_ron_2003_2025.csv", "transferencias")

# 6) Poblacion ------------------------------------------------------------------------------------------
bajar("https://www.indec.gob.ar/ftp/cuadros/poblacion/c1_proyecciones_prov_2010_2040.xls", "poblacion")
# 7) Monto mensual de la AUH y canasta basica total (datos.gob.ar) --------------------------------------
INFRA = "https://infra.datos.gob.ar/catalog/sspm/dataset/"
bajar(INFRA + "165/distribution/165.1/download/asignacion-universal-por-hijo-pesos-corrientes.csv", "auh",
      "monto_auh_mensual.csv")
bajar(INFRA + "150/distribution/150.1/download/valores-canasta-basica-alimentos-canasta-basica-total-mensual-2016.csv",
      "canasta", "sspm-valores-canasta-basica-alimentos-ca__valores-canasta-basica-alimentos-canasta-basica-total-"
      "mensual-2016.csv")
bajar(INFRA + "59/distribution/59.4/download/canasta-basica-alimentaria-gba-valores-mensuales-pesos-corrientes-"
      "desde-2000.csv", "canasta")

print("\nListo. Archivos en data/")
