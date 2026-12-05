# -*- coding: utf-8 -*-
"""Lector minimo de archivos .RDS (serializacion XDR de R) con un data.frame de columnas numericas,
logicas, de texto o factores. Sin dependencias externas: alcanza para las bases de la EPH."""
import gzip
import bz2
import lzma
import struct
import numpy as np
import pandas as pd


class _R:
    def __init__(self, b):
        self.b, self.i, self.refs = b, 0, []

    def int(self):
        v = struct.unpack(">i", self.b[self.i:self.i + 4])[0]
        self.i += 4
        return v

    def ints(self, n):
        v = np.frombuffer(self.b, dtype=">i4", count=n, offset=self.i).astype(float)
        self.i += 4 * n
        v[v == -2147483648] = np.nan
        return v

    def reals(self, n):
        v = np.frombuffer(self.b, dtype=">f8", count=n, offset=self.i).astype(float)
        self.i += 8 * n
        return v

    def raw(self, n):
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def attrs_dict(self, pl):
        return dict(pl) if isinstance(pl, list) else {}

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = flags & (1 << 9), flags & (1 << 10)
        if t == 254 or t == 242:              # NILVALUE / EMPTYENV
            return None
        if t == 255:                          # REFSXP
            return self.refs[(flags >> 8) - 1]
        if t == 251:                          # BASEENV
            return None
        if t == 253:                          # GLOBALENV
            return None
        if t == 1:                            # SYMSXP
            s = self.item()
            self.refs.append(s)
            return s
        if t == 9:                            # CHARSXP
            n = self.int()
            return None if n == -1 else self.raw(n).decode("latin-1")
        if t in (2, 6, 17):                   # LISTSXP / LANGSXP / ATTRLISTSXP: pairlist
            attr = self.item() if has_attr else None
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()                 # el CDR puede ser otra lista, NIL o cualquier objeto
            out = [(tag, car)]
            if isinstance(cdr, list) and (not cdr or isinstance(cdr[0], tuple)):
                out += cdr
            elif cdr is not None:
                out.append((None, cdr))
            return out
        if t == 238:                          # ALTREP
            info = self.item()
            state = self.item()
            attr = self.item()
            clase = info[0][1] if isinstance(info, list) else None
            if clase == "compact_intseq":
                n, start, inc = state
                return np.arange(start, start + inc * n, inc)
            if clase == "compact_realseq":
                n, start, inc = state
                return np.arange(start, start + inc * n, inc, dtype=float)
            if isinstance(clase, str) and clase.startswith("wrap_"):
                return state[0][1] if isinstance(state, list) else state
            if clase == "deferred_string":
                return state[0][1] if isinstance(state, list) else state
            return state
        if t in (10, 13):                     # LGLSXP / INTSXP
            v = self.ints(self.length())
        elif t == 14:                         # REALSXP
            v = self.reals(self.length())
        elif t == 16:                         # STRSXP
            v = [self.item() for _ in range(self.length())]
        elif t == 19 or t == 20:              # VECSXP / EXPRSXP
            v = [self.item() for _ in range(self.length())]
        elif t == 24:                         # RAWSXP
            v = self.raw(self.length())
        elif t == 4:                          # ENVSXP
            self.int()
            env = {}
            self.refs.append(env)
            self.item(); self.item(); self.item(); self.item()
            return env
        else:
            raise ValueError("tipo SEXP no soportado: %d en %d" % (t, self.i))
        if has_attr:
            at = self.attrs_dict(self.item())
            if t == 19 and "names" in at:
                return {"__df__": True, "names": at["names"], "cols": v, "attrs": at}
            if t == 13 and "levels" in at:
                lv = at["levels"]
                return np.array([lv[int(k) - 1] if k == k else None for k in v], dtype=object)
        return v


def leer_rds(ruta):
    b = open(ruta, "rb").read()
    for f in (gzip.decompress, bz2.decompress, lzma.decompress):
        try:
            b = f(b)
            break
        except Exception:
            pass
    r = _R(b)
    assert r.raw(2) == b"X\n", "solo formato XDR"
    version = r.int()
    r.int(); r.int()
    if version == 3:
        r.raw(r.int())
    obj = r.item()
    cols = {}
    for nombre, c in zip(obj["names"], obj["cols"]):
        if isinstance(c, dict):
            continue
        cols[nombre] = c
    return pd.DataFrame(cols)
