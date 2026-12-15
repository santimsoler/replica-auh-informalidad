# Datos

Esta carpeta no se versiona. Para completarla:

```bash
python descargas/descargar_datos.py
```

Estructura esperada:

```
data/eph/                 EPH_usu_{trimestre}_Trim_{año}_txt.zip, 2019-2026 (INDEC)
data/eph_2005_2011/       t{trimestre}{aa}_dta.zip, 1er y 2do trimestre 2005-2011 (sitio anterior del INDEC)
data/oede/                provinciales_serie_empleo_trimestral_2dig.xlsx (OEDE, Ministerio de Trabajo)
data/cepal/               Jurisdiccion_52sectores.xlsx (VAB provincial, 52 ramas, CEPAL, actualización 2024)
data/empleo_publico/      planta_ocupada.xlsx (planta ocupada de la APNF provincial, DNAP, Ministerio de Economía)
data/bess/                boletin_provincias_{aaff,activos,pnc}_2026.xlsx y boletin_provincias_aaff_2024.xlsx (edición de mayo de 2024, recuperada de web.archive.org) (Secretaría de Seguridad Social)
data/transferencias/      tna_por_provincia.csv (Presupuesto Abierto, partidas 5.7 y 5.8) y serie_ron_2003_2025.csv
data/poblacion/           c1_proyecciones_prov_2010_2040.xls (INDEC)
```

Las versiones usadas en `results/`: EPH hasta 2026T2, OEDE hasta 2026T1, BESS por jurisdicción con titulares de AUH a mayo de 2026, Presupuesto Abierto 2026 con datos al 29/11/2026.

EPH 2014T1, 2015T1-T2 y 2016T2-T4: no están en el sitio del INDEC; se tomaron de las copias del paquete `eph` de R (github.com/holatam/data, archivos `.RDS`) y se guardaron en `data/eph/` con el formato de las bases usuarias (`EPH_usu_{q}_Trim_{y}_txt.zip`). La conversión usa `descargas/rds_lector.py`.

Canasta básica (data/canasta/): CBT y CBA del adulto equivalente GBA, mensual desde abril de 2016 (datos.gob.ar 150.1) y desde 2000 hasta diciembre de 2006 (datos.gob.ar 59.4); CBT por regiones desde 2016. Monto mensual de la AUH desde noviembre de 2009: data/auh/monto_auh_mensual.csv (datos.gob.ar 165.1).

Aportantes por régimen y jurisdicción (BESS, cuadro 1.1): data/bess/boletin_provincias_activos_{2023,2024,2025,2026}.xlsx (mayo de cada año; 2023 recuperado de web.archive.org, 2024 y 2025 del sitio de argentina.gob.ar).
