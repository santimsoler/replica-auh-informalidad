# -*- coding: utf-8 -*-
"""Figuras del README a partir de los resultados en results/."""
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from comun import RES, FIG

AZUL, NARANJA = "#257de0", "#f47230"          # con hijos / AUH  |  sin hijos / canal fiscal
TEXTO, TEXTO2, GRILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRILLA,
                     "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2, "text.color": TEXTO,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRILLA,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


def leer(archivo, hoja):
    return pd.read_csv(os.path.join(RES, "%s__%s.csv" % (archivo, hoja)))


def titulo(ax, t, s=None):
    ax.set_title(t, loc="left", fontsize=12, fontweight="semibold", color=TEXTO, pad=22 if s else 8)
    if s:
        ax.text(0, 1.02, s, transform=ax.transAxes, fontsize=9, color=TEXTO2, va="bottom")


def serie(ax, x, y, color, etiqueta, dy=0):
    ax.plot(x, y, color=color, lw=2, marker="o", ms=5.5, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.annotate(etiqueta, (x[-1], y[-1]), xytext=(7, dy), textcoords="offset points", va="center",
                fontsize=9, color=TEXTO)


def desplazamientos(a, b, minimo=1.2):
    """Separa verticalmente (en puntos) dos etiquetas finales si sus valores estan muy cerca."""
    if abs(a - b) >= minimo:
        return 0, 0
    return (6, -6) if a >= b else (-6, 6)


# 1. Replica 2009: tasas por panel -----------------------------------------------------------
t = leer("01_replica_gg_2009", "tasas")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = list(t.panel)
serie(ax, x, list(t.tasa_con_hijos), AZUL, "Con hijos")
serie(ax, x, list(t.tasa_sin_hijos), NARANJA, "Sin hijos")
ax.axvline(3.5, color=TEXTO2, lw=1, ls="--")
ax.text(3.55, ax.get_ylim()[1] * 0.97, "AUH (dic-2009)", fontsize=8.5, color=TEXTO2, va="top")
ax.set_ylabel("% que pasa a empleo registrado")
ax.set_ylim(0, 30)
titulo(ax, "Réplica 2009: tasa de formalización por panel",
       "EPH 1er semestre 2005-2011, informales o desocupados, deciles 1-3. En el paper el grupo sin hijos sube ~11 pp tras 2009.")
fig.savefig(os.path.join(FIG, "fig1_replica_2009_tasas.png"))
plt.close(fig)

# 2. Replica 2009: coeficientes paper vs replica ----------------------------------------------
c = leer("01_replica_gg_2009", "cuadro2_pnc").head(3)
d = leer("02_diagnostico_definiciones_2009", "definiciones")
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
etq = ["(1) sin\ncontroles", "(2) con\ncontroles", "(3) sin\ndesocupados"]
ax.barh([i + 0.18 for i in range(3)], 100 * c.paper_treat_x_post, height=0.32, color=TEXTO2, label="Paper")
ax.barh([i - 0.18 for i in range(3)], 100 * c.probit_efecto_marginal, height=0.32, color=AZUL, label="Réplica")
ax.set_yticks(range(3), etq)
ax.invert_yaxis()
ax.axvline(0, color=TEXTO, lw=0.8)
ax.set_xlabel("Con hijos x Post, efecto marginal probit (pp)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
titulo(ax, "Efecto de la AUH 2009\n")
ax = axs[1]
dd = d[d.misma_definicion_t_y_t1 == True].copy()
lab = {"legal": "Definición legal", "productiva": "Definición productiva", "paper": "Paper"}
dd["etq"] = dd.informalidad_en_t.map(lab)
ax.barh(range(len(dd)), 100 * dd.post_control, height=0.45,
        color=[TEXTO2 if e == "Paper" else NARANJA for e in dd.etq])
ax.set_yticks(range(len(dd)), dd.etq)
ax.invert_yaxis()
ax.axvline(0, color=TEXTO, lw=0.8)
ax.set_xlabel("Cambio post-2009 del grupo sin hijos (pp)")
for i, v in enumerate(100 * dd.post_control):
    ax.annotate("%+.1f" % v, (max(v, 0), i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
titulo(ax, "Dónde está la diferencia\n")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_replica_2009_coeficientes.png"))
plt.close(fig)

# 3. 2024: event study (ampliada) y tasas (estricta) --------------------------------------------
ev = leer("03_did_2024", "event_study")
b = ev[ev.version == "ampliada T1-T4"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.2, 3.8))
xs = range(len(b))
col = [AZUL if e == "post" else TEXTO2 for e in b.etapa]
for i, r in b.iterrows():
    ax.plot([i, i], [100 * (r.coef - 1.96 * r.ee), 100 * (r.coef + 1.96 * r.ee)], color=col[i], lw=2,
            solid_capstyle="round")
ax.scatter(xs, 100 * b.coef, color=col, s=42, zorder=3, edgecolor="white", linewidth=1.2)
ax.axhline(0, color=TEXTO, lw=0.8)
corte = list(b.etapa).index("post") - 0.5
ax.axvline(corte, color=TEXTO2, lw=1, ls="--")
ax.text(corte + 0.1, ax.get_ylim()[1] * 0.92, "duplicación (mar-2024)", fontsize=8.5, color=TEXTO2)
ax.set_xticks(list(xs), b.panel, rotation=45, ha="right")
ax.set_ylabel("Con hijos x panel (pp, ref. 2019T1)")
titulo(ax, "Duplicación 2024: event study panel por panel",
       "Diferencia en la probabilidad de formalizarse, con intervalo del 95%. Gris = antes, azul = después.")
fig.savefig(os.path.join(FIG, "fig3_did_2024_event_study.png"))
plt.close(fig)

ta = leer("03_did_2024", "tasas")
a = ta[ta.version == "estricta"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = list(a.panel)
d1, d2 = desplazamientos(a.tasa_con_hijos.iloc[-1], a.tasa_sin_hijos.iloc[-1])
serie(ax, x, list(a.tasa_con_hijos), AZUL, "Con hijos", d1)
serie(ax, x, list(a.tasa_sin_hijos), NARANJA, "Sin hijos", d2)
i_tr = x.index("2023-2024")
ax.axvspan(i_tr - 0.4, i_tr + 0.4, color=GRILLA, zorder=0)
ax.text(i_tr, 1, "transición", ha="center", fontsize=8, color=TEXTO2)
ax.set_ylim(0, 16)
ax.set_ylabel("% que pasa a empleo registrado")
titulo(ax, "Duplicación 2024: tasa de formalización (versión estricta)",
       "EPH 1er semestre, una observación por persona; sin paneles 2020-21 (pandemia).")
fig.savefig(os.path.join(FIG, "fig4_did_2024_tasas.png"))
plt.close(fig)

# 4. Panel provincial: indice de empleo registrado ----------------------------------------------
idx = leer("04_panel_provincial", "indice_empleo")
idx["x"] = idx.anio + (idx.trim - 1) / 4
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for g_, color in (("cobertura AUH alta", AZUL), ("cobertura AUH baja", NARANJA)):
    s = idx[idx.grupo == g_].sort_values("x")
    for tramo in (s[s.anio < 2020], s[s.anio > 2020]):
        ax.plot(tramo.x, tramo.indice_2023_100, color=color, lw=2)
    ax.annotate(g_.replace("cobertura AUH ", "Cobertura AUH "), (s.x.iloc[-1], s.indice_2023_100.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
ax.axvline(2024.25, color=TEXTO2, lw=1, ls="--")
ax.set_ylabel("Índice (2023 = 100)")
titulo(ax, "Empleo asalariado registrado privado por grupo de provincias",
       "OEDE/SIPA. Provincias por encima y por debajo de la mediana de cobertura de AUH. 2020 omitido.")
fig.savefig(os.path.join(FIG, "fig5_empleo_provincial.png"))
plt.close(fig)

# 5. Canal fiscal: event study conjunto ---------------------------------------------------------
e = leer("05_canal_fiscal", "event_study")
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for k, (expo, color, et) in enumerate((("cobertura_auh", AZUL, "Cobertura AUH"),
                                       ("recorte_tna", NARANJA, "Recorte de transferencias"))):
    s = e[e.exposicion == expo].sort_values("anio")
    xx = s.anio + (k - 0.5) * 0.18
    for xi, (_, r) in zip(xx, s.iterrows()):
        ax.plot([xi, xi], [100 * (r.coef - 1.96 * r.ee_cluster_prov), 100 * (r.coef + 1.96 * r.ee_cluster_prov)],
                color=color, lw=2, solid_capstyle="round")
    ax.scatter(xx, 100 * s.coef, color=color, s=36, zorder=3, edgecolor="white", linewidth=1.2, label=et)
ax.axhline(0, color=TEXTO, lw=0.8)
ax.axvline(2023.5, color=TEXTO2, lw=1, ls="--")
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
ax.set_ylabel("% de empleo por 1 DE (ref. 2023)")
titulo(ax, "Canal AUH y canal fiscal en la misma regresión",
       "Log empleo registrado privado provincial; intervalos del 95% (cluster por provincia).")
fig.savefig(os.path.join(FIG, "fig6_canal_fiscal.png"))
plt.close(fig)
print("Figuras en results/figuras/")

# 6. 2024: todas las estimaciones frente al efecto de 2009 del paper ------------------------------
pr = leer("03_did_2024", "principal")
rb = leer("03_did_2024", "robustez")
ht = leer("03_did_2024", "heterogeneidad")
filas = []
for _, r in pr[pr.version == "estricta"].head(3).iterrows():
    filas.append(("Principal", "Estricta " + r.especificacion.split(" ")[0], r.mco_treat_x_post, r.ee))
for _, r in pr[pr.version == "ampliada T1-T4"].iterrows():
    if r.especificacion.startswith("(2)"):
        filas.append(("Principal", "Ampliada T1-T4 (2)", r.mco_treat_x_post, r.ee))
for _, r in rb.iterrows():
    filas.append(("Robustez (paper, Cuadros 3-4)", r.chequeo, r.coef, r.ee))
for _, r in ht.iterrows():
    filas.append(("Heterogeneidad (Cuadros 5-6)", r.grupo, r.coef, r.ee))
F = pd.DataFrame(filas, columns=["bloque", "etq", "coef", "ee"])
F = F[F.ee < 0.06].reset_index(drop=True)          # se omiten estimaciones con muestras muy chicas
fig, ax = plt.subplots(figsize=(8.2, 0.32 * len(F) + 1.6))
ypos, etqs, y0 = [], [], 0
for bloque, g in F.groupby("bloque", sort=False):
    ax.text(-0.215, y0 - 0.2, bloque, fontsize=9, fontweight="bold", color=TEXTO, va="center",
            transform=ax.get_yaxis_transform())
    y0 += 1
    for _, r in g.iterrows():
        ax.plot([100 * (r.coef - 1.96 * r.ee), 100 * (r.coef + 1.96 * r.ee)], [y0, y0], color=AZUL, lw=2,
                solid_capstyle="round")
        ax.scatter(100 * r.coef, y0, color=AZUL, s=28, zorder=3, edgecolor="white", linewidth=1)
        ypos.append(y0)
        etqs.append(r.etq)
        y0 += 1
    y0 += 0.4
ax.axvline(0, color=TEXTO, lw=0.8)
ax.axvline(-7.65, color=NARANJA, lw=1.5, ls="--")
ax.text(-7.9, -0.6, "AUH 2009 según el paper (−7,7 pp)", fontsize=8.5, color=TEXTO, ha="right")
ax.set_yticks(ypos, etqs, fontsize=8.5)
ax.set_ylim(y0, -1.2)
ax.set_xlabel("Con hijos × post (pp), intervalo del 95%")
titulo(ax, "Duplicación 2024: todas las estimaciones",
       "EPH, diseño de Garganta y Gasparini. Solo la discontinuidad (N = 645, muy imprecisa) incluye el efecto de 2009.")
fig.savefig(os.path.join(FIG, "fig7_did_2024_robusteces.png"))
plt.close(fig)
print("Figura 7 lista")

# ---------------------------------------------------------------- Figura 8: PNC, DiD con ventana movil
R8 = leer("08_pnc_ventana_movil", "ventana_movil")
fig, ax = plt.subplots(figsize=(8.2, 4.3))
ax.axvspan(2009, 2013, color="#f2f2f2", zorder=0)
ax.text(2011, 1.0, "mayor expansión de PNC\n(2009-2012)", transform=ax.get_xaxis_transform(), ha="center",
        va="top", fontsize=8.5, color=TEXTO2)
for esp, color, etq in (("6 vs 6, aumento 2003-08", AZUL, "grupos por aumento 2003-08"),
                        ("6 vs 6, aumento 2008-15", NARANJA, "grupos por aumento 2008-15")):
    d = R8[(R8.especificacion == esp) & (R8.ventana_trim == 8)]
    x = d.anio + (d.trim - 1) / 4
    if color == AZUL:
        ax.fill_between(x, d.beta_pct - 196 * d.ee_cluster, d.beta_pct + 196 * d.ee_cluster, color=AZUL, alpha=0.15,
                        lw=0)
    ax.plot(x, d.beta_pct, color=color, lw=2, label=etq)
ax.axhline(0, color=TEXTO, lw=0.8)
ax.set_xlabel("Corte (ventana de 8 trimestres antes y 8 después)")
ax.set_ylabel("Tratadas − control (%)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
titulo(ax, "PNC por invalidez y empleo registrado privado",
       "Las 6 provincias con mayor aumento de PNC contra las 6 con menor aumento. Banda: IC 95% (grupos 2003-08).")
fig.savefig(os.path.join(FIG, "fig8_pnc_ventana_movil.png"))
plt.close(fig)
print("Figura 8 lista")

# ---------------------------------------------------------------- Figura 9: 5 provincias con mas PNC vs 5 con menos
S9 = leer("10_pnc_grupos", "series")
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
for ax, var, tit in ((axs[0], "pnc100", "PNC por invalidez cada 100 hab."),
                     (axs[1], "emp_formal", "Empleo formal, bajos ingresos 18-64 (%)")):
    for grupo, color in (("tratadas (5)", AZUL), ("control (5)", NARANJA)):
        g = S9[S9.grupo == grupo]
        for tramo in (g[g.anio <= 2014], g[g.anio.between(2017, 2019)], g[g.anio >= 2021]):
            ax.plot(tramo.anio, tramo[var], color=color, lw=2, marker="o", ms=3.5)
        ax.plot([], [], color=color, lw=2, label="más PNC: SE, Chaco, Formosa, Misiones, Corrientes" if color == AZUL
                else "menos PNC: TdF, CABA, Santa Cruz, Santa Fe, Chubut")
    ax.set_title(tit, loc="left", fontsize=10, color=TEXTO)
axs[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Las 5 provincias con más PNC frente a las 5 con menos (EPH, deciles 1-3)", x=0.07, ha="left",
             fontsize=12, fontweight="semibold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig9_pnc_grupos.png"))
plt.close(fig)
print("Figura 9 lista")

# ---------------------------------------------------------------- Figura 10: crecimiento de PNC y del empleo formal
R10 = leer("11_pnc_crecimiento_ventana", "ventanas")
R10 = R10[R10.resultado_pp == "d_emp_formal"]
fig, ax = plt.subplots(figsize=(8.2, 4.3))
ax.axvspan(2003.6, 2011.4, color="#f2f2f2", zorder=0)
ax.text(2007.5, 1.0, "ventanas dentro de la expansión", transform=ax.get_xaxis_transform(), ha="center", va="top",
        fontsize=8.5, color=TEXTO2)
for k, color, dx in ((3, AZUL, -0.12), (5, NARANJA, 0.12)):
    d = R10[R10.k_anios == k]
    ax.errorbar(d.desde + dx, d.beta, yerr=1.96 * d.ee_hc1, fmt="o", color=color, ms=5, lw=1.5, capsize=0,
                label="ventanas de %d años" % k)
ax.axhline(0, color=TEXTO, lw=0.8)
ax.set_ylim(-6, 6)
ax.set_xticks(range(2004, 2023, 2))
ax.set_xlabel("Año inicial de la ventana")
ax.set_ylabel("pp de empleo formal por PNC cada 100 hab.")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
titulo(ax, "Crecimiento de las PNC y del empleo formal de los pobres",
       "24 provincias, EPH deciles 1-3, 18-64 años. Intervalo del 95% (recortado en ±6).")
fig.savefig(os.path.join(FIG, "fig10_pnc_crecimiento_ventana.png"))
plt.close(fig)
print("Figura 10 lista")
