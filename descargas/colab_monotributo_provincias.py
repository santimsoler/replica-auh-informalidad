# Celda de Colab: cuadros de los anuarios de Estadisticas Tributarias (ARCA) 2008-2024 con regimen simplificado
# o monotributo por provincia. Resultado: solo hay recaudacion por jurisdiccion (cuadros 1.3.2.1 y 1.3.2.2,
# 2014-2024), copiados a data/arca/. Los anuarios 2008-2014 no traen planillas legibles dentro del zip.
!pip -q install xlrd openpyxl
import io, os, re, zipfile, requests, pandas as pd
from google.colab import files

BASE = "https://contenidos.afip.gob.ar/institucional/estudios/archivos/estadisticasTributarias/"
ZIPS = {2024: "Estadisticas-Tributarias-2024.zip", 2023: "Estadisticas-Tributarias-2023.zip",
        2022: "estadisticas-Tributarias-2022.zip", 2021: "Estadisticas-Tributarias-2021.zip",
        2020: "Publicacion-2020.zip", 2019: "Public2019.zip"}
ZIPS.update({a: "estadisticasTributarias%d.zip" % a for a in range(2008, 2019)})
OUT = "/content/monotributo_prov"
os.makedirs(OUT, exist_ok=True)


def planillas(z, prefijo=""):
    for n in z.namelist():
        b = z.read(n)
        if n.lower().endswith(".zip"):
            yield from planillas(zipfile.ZipFile(io.BytesIO(b)), prefijo + n + "/")
        elif n.lower().endswith((".xls", ".xlsx")):
            yield prefijo + n, b


for anio, nom in sorted(ZIPS.items()):
    z = zipfile.ZipFile(io.BytesIO(requests.get(BASE + nom, headers={"User-Agent": "Mozilla/5.0"}, timeout=300).content))
    for n, b in planillas(z):
        if re.search(r"1\.3\.2\.[12]\.xls$", n):
            open(os.path.join(OUT, "%d__%s" % (anio, re.sub(r"[^\w.]+", "_", n))), "wb").write(b)
!cd /content && zip -qr monotributo_prov.zip monotributo_prov
files.download("/content/monotributo_prov.zip")
