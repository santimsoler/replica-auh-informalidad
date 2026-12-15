# -*- coding: utf-8 -*-
"""Procesa los microdatos de los censos 2010 y 2022 (REDATAM convertido a CSV, github.com/pachadotdev/
redatam-microdata, release 2.0.2: ARG2010.zip y ARG2022.zip en data/censo_raw/, no versionados por su tamanio).

Salida: data/censo/censo{2010,2022}_dpto_aglo.csv con conteos por departamento x aglomerado x urbano/rural:
  pob, pob18_59, pen18_59 (cobra jubilacion o pension), pnc18_59 (2010: "solo pension no contributiva";
  2022: "solo pension de otro tipo", que incluye las no contributivas), pob18_64, ocup18_64,
  formal18_64 (le descuentan o aporta por si mismo), asal18_64, asal_desc (asalariado con descuento),
  cp18_64 (cuenta propia), cp_aporta (cuenta propia que aporta). n = registros sin expandir.
  Mecanismo (18-59): pnc_ocup y pnc_formal (quienes cobran solo PNC: ocupados y ocupados registrados);
  nopen18_59, nopen_ocup, nopen_formal (quienes no cobran jubilacion ni pension).
  Aproximacion a la PNC por invalidez: pnc_inv18_59 (cobran solo PNC, sin las mujeres con 7 o mas hijos nacidos
  vivos, que pueden cobrar la pension a madres de 7 hijos; 2010 p37, 2022 p35), pnc_m7_18_59, pnc_inv_ocup,
  pnc_inv_formal.
El archivo de 2010 es el del cuestionario ampliado (CPV2010A): muestra en las localidades de 50.000 habitantes
o mas y todas las viviendas en las menores; se expande con el factor del hogar (exph). 2022 es el censo completo.
2001 (solo empleo registrado, para el placebo): p3 edad, cp7 categoria (1-2 obrero o empleado, 4 cuenta
propia), cp9 (1 le descuentan, 2 aporta). Variables: 2010 p03 edad, p16 tipo de jubilacion/pension, p32 categoria (1 obrero o empleado, 3 cuenta
propia), p34 descuento jubilatorio, p35 aporta por si mismo; 2022 edad, p21, condact (1 ocupado), p30
(1 servicio domestico, 2 empleado, 3 cuenta propia), descapor (1 le descuentan, 2 aporta, 3 no).
"""
import os
import sys
import zipfile
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(RAIZ, "data", "censo_raw")
OUT = os.path.join(RAIZ, "data", "censo")
os.makedirs(OUT, exist_ok=True)


def leer(z, f, sep, cols):
    """Lee columnas numericas por partes (los archivos grandes no entran enteros en memoria)."""
    partes = []
    for ch in pd.read_csv(z.open(f), sep=sep, usecols=cols, chunksize=3_000_000, dtype=str):
        partes.append(ch.apply(lambda c: pd.to_numeric(c, errors="coerce")).fillna(-1).astype(np.int64))
    return pd.concat(partes, ignore_index=True)


def mapa(vals_ref, vals):
    m = np.full(int(vals_ref.max()) + 1, -1, dtype=np.int64)
    m[vals_ref.to_numpy()] = vals.to_numpy()
    return m


def procesar(anio):
    z = zipfile.ZipFile(os.path.join(RAW, "ARG%d.zip" % anio))
    sep = ";" if anio in (2001, 2010) else ","
    dp = leer(z, "dpto.csv", sep, ["dpto_ref_id", "dpto"])
    fr = leer(z, "frac.csv", sep, ["frac_ref_id", "dpto_ref_id"])
    ra = leer(z, "radio.csv", sep, ["radio_ref_id", "frac_ref_id"])
    m_dp = mapa(dp.dpto_ref_id, dp.dpto)
    m_fr = mapa(fr.frac_ref_id, fr.dpto_ref_id)
    m_ra = mapa(ra.radio_ref_id, ra.frac_ref_id)
    if anio in (2001, 2010):
        sg = leer(z, "seg.csv", sep, ["seg_ref_id", "radio_ref_id"])
        m_sg = mapa(sg.seg_ref_id, sg.radio_ref_id)
        vi = leer(z, "vivienda.csv", sep, ["vivienda_ref_id", "seg_ref_id", "aglo" if anio == 2001 else "codaglo", "urp"])
        vi = vi.rename(columns={"aglo": "codaglo"})
        radio_v = m_sg[vi.seg_ref_id.to_numpy()]
    else:
        vi = leer(z, "vivienda.csv", sep, ["vivienda_ref_id", "radio_ref_id", "codaglo", "urp"])
        radio_v = vi.radio_ref_id.to_numpy()
    dpto_v = m_dp[m_fr[m_ra[radio_v]]]
    aglo_v = pd.to_numeric(vi.codaglo, errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    urp_v = pd.to_numeric(vi.urp, errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    vid = vi.vivienda_ref_id.to_numpy()
    m_vd, m_va, m_vu = (np.full(vid.max() + 1, -1, dtype=np.int64) for _ in range(3))
    m_vd[vid], m_va[vid], m_vu[vid] = dpto_v, aglo_v, urp_v
    del vi
    # 2010: el archivo es el cuestionario ampliado (muestra en las localidades grandes): se pondera con exph
    ho = leer(z, "hogar.csv", sep, ["hogar_ref_id", "vivienda_ref_id"] + (["exph"] if anio == 2010 else []))
    hid = ho.hogar_ref_id.to_numpy()
    m_hd, m_ha, m_hu = (np.full(hid.max() + 1, -1, dtype=np.int64) for _ in range(3))
    m_hw = np.ones(hid.max() + 1, dtype=np.float64)
    vv = ho.vivienda_ref_id.to_numpy()
    m_hd[hid], m_ha[hid], m_hu[hid] = m_vd[vv], m_va[vv], m_vu[vv]
    if anio == 2010:
        m_hw[hid] = ho.exph.to_numpy()
    del ho
    print(anio, "geografia lista; departamentos:", len(np.unique(dpto_v[dpto_v >= 0])), flush=True)

    if anio == 2001:
        cols = ["hogar_ref_id", "p3", "cp7", "cp9"]
    elif anio == 2010:
        cols = ["hogar_ref_id", "p02", "p03", "p16", "p32", "p34", "p35", "p37"]
    else:
        cols = ["hogar_ref_id", "p02", "edad", "p21", "condact", "p30", "descapor", "p35"]
    acc = []
    n = 0
    for ch in pd.read_csv(z.open("persona.csv"), sep=sep, usecols=cols, chunksize=3_000_000, dtype=str):
        ch = ch.apply(lambda c: pd.to_numeric(c, errors="coerce")).fillna(-1).astype(np.int64)
        h = ch.hogar_ref_id.to_numpy()
        if anio == 2001:          # 2001: sin tipo de pension (solo para el placebo del empleo registrado)
            edad = ch.p3.to_numpy()
            pen = pnc = np.zeros(len(ch), dtype=bool)
            ocup = ch.cp7.isin([1, 2, 3, 4, 5, 6]).to_numpy()
            asal = ch.cp7.isin([1, 2]).to_numpy()
            cp = (ch.cp7 == 4).to_numpy()
            desc = (ch.cp9 == 1).to_numpy()
            aporta = (ch.cp9 == 2).to_numpy()
        elif anio == 2010:
            edad = ch.p03.to_numpy()
            pen = ch.p16.isin([1, 2, 3, 4]).to_numpy()
            pnc = (ch.p16 == 4).to_numpy()
            ocup = ch.p32.isin([1, 2, 3, 4]).to_numpy()
            asal = (ch.p32 == 1).to_numpy()
            cp = (ch.p32 == 3).to_numpy()
            desc = (ch.p34 == 1).to_numpy()
            aporta = (ch.p35 == 1).to_numpy()
            # mujeres (p02 = 2) con 7 hijos nacidos vivos o mas (p37): posibles "madres de 7 hijos"
            m7 = ((ch.p02 == 2) & (ch.p37 >= 7) & (ch.p37 < 100)).to_numpy()
        else:
            edad = ch.edad.to_numpy()
            pen = ch.p21.isin([1, 2, 3, 4]).to_numpy()
            pnc = (ch.p21 == 4).to_numpy()
            ocup = (ch.condact == 1).to_numpy()
            asal = ch.p30.isin([1, 2]).to_numpy()
            cp = (ch.p30 == 3).to_numpy()
            desc = (ch.descapor == 1).to_numpy()
            aporta = (ch.descapor == 2).to_numpy()
            # 2022: mujer = p02 1; hijos nacidos vivos = p35
            m7 = ((ch.p02 == 1) & (ch.p35 >= 7) & (ch.p35 < 100)).to_numpy()
        if anio == 2001:
            m7 = np.zeros(len(ch), dtype=bool)
        a1859 = (edad >= 18) & (edad <= 59)
        a1864 = (edad >= 18) & (edad <= 64)
        o = ocup & a1864
        wgt = m_hw[h]
        D = pd.DataFrame({"dpto": m_hd[h], "aglo": m_ha[h], "urp": m_hu[h], "n": 1, "pob": wgt,
                          "pob18_59": wgt * a1859, "pen18_59": wgt * (a1859 & pen), "pnc18_59": wgt * (a1859 & pnc),
                          "pob18_64": wgt * a1864, "ocup18_64": wgt * o, "formal18_64": wgt * (o & (desc | aporta)),
                          "asal18_64": wgt * (o & asal), "asal_desc": wgt * (o & asal & desc),
                          "cp18_64": wgt * (o & cp), "cp_aporta": wgt * (o & cp & aporta),
                          # mecanismo: situacion laboral de quienes cobran solo PNC y de quienes no cobran nada
                          "pnc_ocup": wgt * (a1859 & pnc & ocup), "pnc_formal": wgt * (a1859 & pnc & ocup & (desc | aporta)),
                          "nopen18_59": wgt * (a1859 & ~pen), "nopen_ocup": wgt * (a1859 & ~pen & ocup),
                          "nopen_formal": wgt * (a1859 & ~pen & ocup & (desc | aporta)),
                          # aproximacion a la PNC por invalidez: sin las mujeres con 7 hijos o mas (madres de 7 hijos)
                          "pnc_inv18_59": wgt * (a1859 & pnc & ~m7), "pnc_m7_18_59": wgt * (a1859 & pnc & m7),
                          "pnc_inv_ocup": wgt * (a1859 & pnc & ~m7 & ocup),
                          "pnc_inv_formal": wgt * (a1859 & pnc & ~m7 & ocup & (desc | aporta)),
                          # registro declarado de los pensionados: descuento (asalariados) o aporte propio, por categoria
                          "pnc_inv_asal": wgt * (a1859 & pnc & ~m7 & ocup & asal),
                          "pnc_inv_asal_desc": wgt * (a1859 & pnc & ~m7 & ocup & asal & desc),
                          "pnc_inv_cp": wgt * (a1859 & pnc & ~m7 & ocup & cp),
                          "pnc_inv_cp_aporta": wgt * (a1859 & pnc & ~m7 & ocup & cp & aporta),
                          "pnc_inv_aporta": wgt * (a1859 & pnc & ~m7 & ocup & aporta & ~desc)})
        acc.append(D.groupby(["dpto", "aglo", "urp"]).sum())
        n += len(ch)
        print(anio, "personas procesadas:", n, flush=True)
    R = pd.concat(acc).groupby(level=[0, 1, 2]).sum().reset_index()
    R.to_csv(os.path.join(OUT, "censo%d_dpto_aglo.csv" % anio), index=False)
    print(anio, "listo:", R.n.sum(), "registros,", round(R.pob.sum()), "personas expandidas;", R.dpto.nunique(), "departamentos", flush=True)


for a in [int(x) for x in sys.argv[1:]] or [2001, 2010, 2022]:
    procesar(a)
