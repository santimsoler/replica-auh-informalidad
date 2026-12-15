# -*- coding: utf-8 -*-
"""Censos 2001, 2010 y 2022: empleo registrado de los adultos de 18 a 64 anios segun haya menores de 18 en el
hogar, por departamento (para la diferencia en diferencias de la AUH a nivel departamental, script 43b).

Primera pasada: cantidad de menores de 18 por hogar. Segunda pasada: conteos por departamento x con_hijos (hay
al menos un menor de 18 en el hogar) x sexo de: pob18_64, ocup, formal (le descuentan o aporta), asal, asal_desc,
cp, cp_aporta, ocup_comercio (rama comercio, para la heterogeneidad), y los mismos para los adultos sin
educacion superior (2010 y 2022; en 2001 no se identifica bien el nivel y se usan todos).
2010 (cuestionario ampliado) se expande con el factor del hogar (exph). Salida: data/censo/hijos{anio}_dpto.csv
"""
import os
import sys
import zipfile
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(RAIZ, "data", "censo_raw")
OUT = os.path.join(RAIZ, "data", "censo")
CH = 3_000_000


def num(df):
    return df.apply(lambda c: pd.to_numeric(c, errors="coerce")).fillna(-1).astype(np.int64)


def leer(z, f, sep, cols):
    return pd.concat([num(c) for c in pd.read_csv(z.open(f), sep=sep, usecols=cols, chunksize=CH, dtype=str)],
                     ignore_index=True)


def mapa(ref, val):
    m = np.full(int(ref.max()) + 1, -1, dtype=np.int64)
    m[ref.to_numpy()] = val.to_numpy()
    return m


def procesar(anio):
    z = zipfile.ZipFile(os.path.join(RAW, "ARG%d.zip" % anio))
    sep = "," if anio == 2022 else ";"
    dp = leer(z, "dpto.csv", sep, ["dpto_ref_id", "dpto"])
    fr = leer(z, "frac.csv", sep, ["frac_ref_id", "dpto_ref_id"])
    ra = leer(z, "radio.csv", sep, ["radio_ref_id", "frac_ref_id"])
    m_dp, m_fr, m_ra = mapa(dp.dpto_ref_id, dp.dpto), mapa(fr.frac_ref_id, fr.dpto_ref_id), mapa(ra.radio_ref_id, ra.frac_ref_id)
    if anio == 2022:
        vi = leer(z, "vivienda.csv", sep, ["vivienda_ref_id", "radio_ref_id"])
        radio_v = vi.radio_ref_id.to_numpy()
    else:
        sg = leer(z, "seg.csv", sep, ["seg_ref_id", "radio_ref_id"])
        vi = leer(z, "vivienda.csv", sep, ["vivienda_ref_id", "seg_ref_id"])
        radio_v = mapa(sg.seg_ref_id, sg.radio_ref_id)[vi.seg_ref_id.to_numpy()]
    m_vd = np.full(vi.vivienda_ref_id.max() + 1, -1, dtype=np.int64)
    m_vd[vi.vivienda_ref_id.to_numpy()] = m_dp[m_fr[m_ra[radio_v]]]
    del vi
    ho = leer(z, "hogar.csv", sep, ["hogar_ref_id", "vivienda_ref_id"] + (["exph"] if anio == 2010 else []))
    nh = ho.hogar_ref_id.max() + 1
    m_hd = np.full(nh, -1, dtype=np.int64)
    m_hd[ho.hogar_ref_id.to_numpy()] = m_vd[ho.vivienda_ref_id.to_numpy()]
    m_hw = np.ones(nh)
    if anio == 2010:
        m_hw[ho.hogar_ref_id.to_numpy()] = ho.exph.to_numpy()
    del ho
    edad_v = {2001: "p3", 2010: "p03", 2022: "edad"}[anio]
    # primera pasada: menores por hogar
    menores = np.zeros(nh, dtype=np.int32)
    for ch in pd.read_csv(z.open("persona.csv"), sep=sep, usecols=["hogar_ref_id", edad_v], chunksize=CH, dtype=str):
        ch = num(ch)
        h = ch.hogar_ref_id.to_numpy()[ch[edad_v].to_numpy() < 18]
        menores += np.bincount(h, minlength=nh).astype(np.int32)
    print(anio, "menores por hogar listos", flush=True)
    if anio == 2001:
        cols = ["hogar_ref_id", "p2", "p3", "cp7", "cp9", "rama2"]
    elif anio == 2010:
        cols = ["hogar_ref_id", "p02", "p03", "p32", "p34", "p35", "p1909", "actletra"]
    else:
        cols = ["hogar_ref_id", "p02", "edad", "condact", "p30", "descapor", "mni", "letra"]
    acc = []
    for ch in pd.read_csv(z.open("persona.csv"), sep=sep, usecols=cols, chunksize=CH, dtype=str):
        if anio == 2010:
            com = (ch.actletra.astype(str).str.strip() == "G").to_numpy()
            ch = num(ch.drop(columns=["actletra"]))
        else:
            ch = num(ch)
        h = ch.hogar_ref_id.to_numpy()
        if anio == 2001:
            edad, mujer = ch.p3.to_numpy(), (ch.p2 == 2).to_numpy()
            ocup = ch.cp7.isin([1, 2, 3, 4, 5, 6]).to_numpy()
            asal, cp = ch.cp7.isin([1, 2]).to_numpy(), (ch.cp7 == 4).to_numpy()
            desc, aporta = (ch.cp9 == 1).to_numpy(), (ch.cp9 == 2).to_numpy()
            sinsup = np.ones(len(ch), dtype=bool)
            com = (ch.rama2 == 7).to_numpy()
        elif anio == 2010:
            edad, mujer = ch.p03.to_numpy(), (ch.p02 == 2).to_numpy()
            ocup = ch.p32.isin([1, 2, 3, 4]).to_numpy()
            asal, cp = (ch.p32 == 1).to_numpy(), (ch.p32 == 3).to_numpy()
            desc, aporta = (ch.p34 == 1).to_numpy(), (ch.p35 == 1).to_numpy()
            sinsup = ~ch.p1909.isin([6, 7, 8]).to_numpy()
        else:
            edad, mujer = ch.edad.to_numpy(), (ch.p02 == 1).to_numpy()
            ocup = (ch.condact == 1).to_numpy()
            asal, cp = ch.p30.isin([1, 2]).to_numpy(), (ch.p30 == 3).to_numpy()
            desc, aporta = (ch.descapor == 1).to_numpy(), (ch.descapor == 2).to_numpy()
            sinsup = (ch.mni <= 5).to_numpy()
            com = (ch.letra == 7).to_numpy()
        a = (edad >= 18) & (edad <= 64)
        o = a & ocup
        f = o & (desc | aporta)
        w = m_hw[h]
        D = pd.DataFrame({"dpto": m_hd[h], "con_hijos": (menores[h] > 0).astype(int), "mujer": mujer.astype(int),
                          "pob18_64": w * a, "ocup": w * o, "formal": w * f, "asal": w * (o & asal),
                          "asal_desc": w * (o & asal & desc), "cp": w * (o & cp), "cp_aporta": w * (o & cp & aporta),
                          "ocup_comercio": w * (o & com),
                          "pob_ss": w * (a & sinsup), "ocup_ss": w * (o & sinsup), "formal_ss": w * (f & sinsup)})
        acc.append(D.groupby(["dpto", "con_hijos", "mujer"]).sum())
    R = pd.concat(acc).groupby(level=[0, 1, 2]).sum().reset_index()
    R.to_csv(os.path.join(OUT, "hijos%d_dpto.csv" % anio), index=False)
    print(anio, "listo:", round(R.pob18_64.sum()), "adultos 18-64", flush=True)


for a in [int(x) for x in sys.argv[1:]] or [2001, 2010, 2022]:
    procesar(a)
