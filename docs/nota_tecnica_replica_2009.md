# Nota técnica: réplica de Garganta y Gasparini (2015) con la EPH 2005-2011

Esta nota documenta el intento de reproducir los resultados de

> Garganta, S. y Gasparini, L. (2015). *The impact of a social program on labor informality: The case of AUH in Argentina*. Journal of Development Economics, 115, 99-110. Versión en castellano: *El impacto de un programa social sobre la informalidad laboral: el caso de la AUH en Argentina*, Documento de Trabajo CEDLAS N° 133.

con los microdatos públicos de la EPH continua. Los valores de referencia del paper se toman del Documento de Trabajo N° 133 (Cuadros 1, 2 y 4 y Figura 1); el documento reporta efectos marginales de un probit, y la réplica reporta MCO y el efecto marginal del probit. Código: [`src/01_replica_gg_2009.py`](../src/01_replica_gg_2009.py) y [`src/02_diagnostico_definiciones_2009.py`](../src/02_diagnostico_definiciones_2009.py).

## 0. Réplica exacta con la base de los autores (diciembre de 2026)

Santiago Garganta compartió la base de análisis (`AUH_2005_2011.dta`) y el do-file que enviaron al *Journal of Development Economics*. Con ellos el Cuadro 3 se reproduce:

| Especificación | Réplica | Paper | N |
|---|---|---|---|
| (1) sin controles | −0,0765 (ee 0,018) | −0,0765 | 16.635 |
| (2) con controles | −0,0693 (ee 0,017) | −0,0695 | 16.635 |
| (3) con sector e interacciones por panel | −0,0833 (ee 0,019) | −0,0821 | 13.777 |

Especificación del do-file: probit con ponderadores semestrales (`pondera`), errores agrupados por panel × región (36 grupos) y efecto marginal de `dprobit`. Resultado: pasar a "formal" (`cond_a2` = 2) partiendo de desocupado, informal o trabajador sin salario (`cond_a1` = 1, 3 o 4) en un hogar sin miembros formales. Muestra: 18-70 años, sin discapacidad, sin educación superior, percentiles 1 a 30 del ingreso per cápita familiar (`pipcf` ≤ 30).

**Diferencias con la réplica sobre las bases del INDEC.** Se emparejó a cada persona de la base de los autores con la EPH del INDEC (código de vivienda, hogar, edad y sexo; 98,1% encontradas):

- Asalariados: formal = con descuento jubilatorio (`PP07H` = 1), sin excepciones. Los que aportan por sí mismos (`PP07I` = 1) son informales para los autores y formales en la réplica.
- **Cuentapropistas: los autores clasifican como formales a los que ganan por encima de un umbral en la ocupación principal (`P21`).** El umbral que mejor separa sube de 580 pesos (2005) a 900 (2009), 1.040 (2010) y 1.450 (2011), con 96% a 99% de aciertos. En la réplica todos los cuentapropistas eran informales. Queda por confirmar con los autores cómo se define el umbral.
- Ponderadores semestrales del CEDLAS (entre 0,25 y 0,65 veces el `PONDERA` trimestral del INDEC).

**Descomposición del efecto** (MCO ponderado con errores agrupados por panel × región; 15.116 personas de la muestra emparejadas entre los dos años):

| Resultado en *t+1* | Post (grupo sin hijos) | Diferencia en diferencias |
|---|---|---|
| Formal según los autores (total) | +0,096 | −0,080 (ee 0,030) |
| Asalariado registrado | +0,020 | −0,020 (ee 0,010; p = 0,05) |
| Cuentapropista por encima del umbral | +0,077 | −0,059 (ee 0,026; p = 0,03) |

Tres cuartas partes del efecto y del salto del grupo sin hijos corresponden a cuentapropistas que pasan a ganar más que el umbral. El efecto sobre el registro como asalariado es de unos −2 pp, similar al que da la réplica con las bases del INDEC y ponderadores (−2,2 a −2,9 pp).

**La regla, aplicada a las bases del INDEC** (`src/00b_regla_autores_eph_indec.py`). El umbral se probó contra otras formas posibles: el ingreso horario separa mucho peor (77% a 80% de aciertos) y el ingreso total individual también (90% a 96%); el umbral no es un percentil fijo (pasa de dejar debajo al 51% de los ocupados en 2005 al 26% en 2011) ni una proporción fija del salario mínimo. Aplicando a las bases del INDEC la definición de los autores (asalariado con descuento jubilatorio o cuentapropista por encima del umbral), con su muestra, el esquema semestral y `PONDERA`, la diferencia en diferencias es −0,048 (Post = +0,060); con la definición legal, −0,026. La regla de los cuentapropistas explica la mayor parte de la brecha con el paper; el resto corresponde a las bases armonizadas del CEDLAS (ingreso per cápita, percentiles y ponderadores semestrales).

Las secciones 1 a 6 documentan el intento anterior de replicar con los microdatos del INDEC, antes de contar con la base de los autores.

## 1. Construcción de la muestra

Siguiendo la sección 4 del documento de trabajo:

| Paso | Implementación |
|---|---|
| Datos | EPH continua, bases usuarias del 1er y 2do trimestre 2005-2011 (sitio anterior del INDEC, formato Stata) |
| Paneles | Seis paneles anuales del primer semestre (2005-06 … 2010-11): persona observada en el trimestre *q* del año *t* y en el mismo trimestre de *t+1* |
| Emparejamiento | `CODUSU` + `NRO_HOGAR` + `COMPONENTE`, exigiendo mismo sexo y una edad entre 0 y 2 años mayor |
| Una observación por persona | Si la persona aparece en T1 y T2 del mismo año (esquema de rotación 2-2-2), se usa T1 |
| Muestra en *t* | 18-70 años; desocupada (`ESTADO` = 2) u ocupada informal; hogar sin ningún miembro formal; deciles 1-3 de IPCF (`DECCFR`); sin educación superior (`NIVEL_ED` ∈ {1,2,3,4,7}) |
| Tratamiento / control | Con / sin menores de 18 años en el hogar |
| Formal (definición legal) | Ocupado con descuento jubilatorio (`PP07H` = 1) o que aporta por sí mismo (`PP07I` = 1) |
| Resultado | Formal en *t+1* |
| Post | Paneles 2009-10 y 2010-11 (AUH desde diciembre de 2009) |

## 2. Lo que se reproduce: la muestra

| | Réplica | Paper |
|---|---|---|
| Observaciones, especificaciones (1)-(2) | 17.044 | 16.635 |
| Observaciones sin desocupados, especificación (3) | 14.528 | 13.777 |
| Tratados / control, paneles pre-AUH | 9.271 / 2.217 | 9.380 / 1.930 |
| Edad (tratados / control) | 36,1 / 44,7 | 36,0 / 44,4 |
| Hombre | 0,563 / 0,590 | 0,552 / 0,596 |
| Jefe de hogar | 0,507 / 0,484 | 0,51 / 0,53 |
| Casado o unido | 0,631 / 0,426 | 0,62 / 0,43 |
| Menores en el hogar (tratados) | 2,65 | 2,72 |

Contar dos veces a quien aparece en T1 y T2 inflaba la muestra a 19.598 observaciones, casi igual a la del 40% más pobre del paper (19.838). Con una observación por persona y panel, el N queda 2,5% por encima del publicado.

Las diferencias apreciables son el ingreso per cápita (161 contra 140 pesos en los tratados y 206 contra 164 en el control) y el tamaño del grupo de control (2.217 contra 1.930, unos 15% más). Sugieren que la variable o el método de deciles no es exactamente el mismo.

## 3. Lo que no se reproduce: la evolución del grupo de control

| | Réplica, MCO | Réplica, efecto marginal probit | Paper, efecto marginal probit |
|---|---|---|---|
| Con hijos × Post, (1) sin controles | +0,005 (p = 0,64) | +0,005 (p = 0,69) | −0,0765*** |
| Con hijos × Post, (2) con controles | +0,006 (p = 0,61) | +0,007 (p = 0,57) | −0,0695*** |
| Con hijos × Post, (3) sin desocupados | +0,014 (p = 0,25) | +0,014 (p = 0,27) | −0,0821*** |
| Post (cambio del grupo sin hijos), (1) | +0,001 | | +0,108*** |
| Tendencias paralelas previas | F(3) = 2,05; p = 0,11 | | sin test formal; el texto describe trayectorias "casi idénticas" |
| Placebo, post = 2008-09 | +0,032 (p = 0,04; N = 9.778) | | +0,026 (ee 0,040; N = 9.094) |
| Placebo, post = 2007-08 (paneles 2005-08) | +0,026 (p = 0,12; N = 7.342) | | −0,009 (ee 0,032; N = 6.992) |

En el paper, el efecto surge porque la tasa de formalización del grupo **sin** hijos sube unos 11 puntos después de 2009 (Post = 0,108), mientras la del grupo con hijos queda estable. En los microdatos públicos, la tasa del grupo sin hijos queda entre 5,6% y 8,4% en todos los paneles; no hay salto en 2010-2011. El placebo de 2008 sí se parece: da un coeficiente positivo de magnitud similar a la del paper (+0,032 contra +0,026), aunque con un error estándar menor. El de 2007 tiene signo opuesto (+0,026 contra −0,009).

| Panel | Sin hijos (%) | Con hijos (%) |
|---|---|---|
| 2005-2006 | 6,1 | 6,4 |
| 2006-2007 | 8,4 | 8,2 |
| 2007-2008 | 7,2 | 9,2 |
| 2008-2009 | 5,6 | 9,4 |
| 2009-2010 | 6,7 | 7,7 |
| 2010-2011 | 7,2 | 10,2 |

El efecto marginal del probit es el efecto del tratamiento sobre los tratados en la escala de probabilidad (Puhani, 2012), con error estándar por método delta.

## 4. Qué se probó para encontrar la diferencia

1. **Definición de formalidad.** Combinaciones de la definición legal (aportes jubilatorios) y la productiva de SEDLAC/CEDLAS (asalariado de empresa de más de 5 personas o del sector público, o patrón de empresa de más de 5), en la muestra y en el resultado. Con la misma definición en *t* y *t+1*:

   | Definición | Cambio post-2009 del grupo sin hijos | Diferencia en diferencias |
   |---|---|---|
   | Legal | +0,001 | +0,005 (p = 0,64) |
   | Productiva | +0,001 | −0,019 (p = 0,18) |
   | Paper | +0,108 | −0,0765 |

   La definición productiva reproduce un rasgo del paper (antes de la AUH, el grupo con hijos se formaliza más), pero tampoco el salto del grupo sin hijos. También se probaron variantes con beneficios laborales (`PP07G1`-`PP07G4`), obra social por el empleo (`PP07G4`), cobertura de obra social (`CH08`), y restringir el resultado a quienes están ocupados o son asalariados en *t+1*: el cambio post-2009 del grupo sin hijos va de −0,8 a +1,8 puntos (hoja `otras_variantes`).

2. **Emparejamiento entre ondas.** La proporción de emparejamientos con sexo o edad incoherentes es estable (7,2%-8,8%) en todos los paneles (hoja `emparejamiento`), incluidos los que usan las bases de 2010-2011, que el INDEC republicó en 2011. No hay indicios de un quiebre en los identificadores.

3. **Una o dos observaciones por persona, desocupados, deciles.** Ajustan el N, pero no el patrón temporal.

4. **Ponderadores (`PONDERA`).** Con las tasas ponderadas, el grupo sin hijos sí sube después de 2009 (de 4,9% en 2008-09 a 10,5% en 2009-10 y 9,0% en 2010-11), y la diferencia en diferencias ponderada (MCO) pasa a −0,022 (ee 0,020; p = 0,25) sin controles, −0,025 (p = 0,22) con controles y −0,001 (p = 0,97) sin desocupados, con Post = +0,032. Código: sección "con ponderadores" de `src/01_replica_gg_2009.py` (hojas `tasas_ponderadas` y `cuadro2_ponderado`). Los ponderadores explican una parte del salto del grupo de control y mueven el resultado en la dirección del paper, pero no alcanzan su magnitud (Post = +0,108; −0,0765).

   | Panel | Sin hijos, sin ponderar (%) | Sin hijos, ponderado (%) | Con hijos, sin ponderar (%) | Con hijos, ponderado (%) |
   |---|---|---|---|---|
   | 2005-2006 | 6,1 | 5,5 | 6,4 | 6,3 |
   | 2006-2007 | 8,4 | 8,6 | 8,2 | 9,4 |
   | 2007-2008 | 7,2 | 6,9 | 9,2 | 9,6 |
   | 2008-2009 | 5,6 | 4,9 | 9,4 | 9,3 |
   | 2009-2010 | 6,7 | 10,5 | 7,7 | 7,8 |
   | 2010-2011 | 7,2 | 9,0 | 10,2 | 11,0 |

## 5. Preguntas para los autores

Para completar la réplica haría falta conocer:

1. La definición operativa de empleo formal e informal con las variables de la EPH (en particular, cómo se clasifica a los cuentapropistas, a los que el Cuadro 5 reporta como "no registrados").
2. Si se usaron ponderadores (`PONDERA`) en las estimaciones o en la Figura 1.
3. Cómo se emparejó a los individuos entre ondas y cómo se trató a quienes aparecen en ambos trimestres del semestre.
4. Qué variable de deciles se usó (`DECCFR` u otra construida a partir del IPCF).
5. Si fuera posible, el código de la estimación.

## 6. Implicancias para este repositorio

- La parte de 2024 usa exactamente el mismo código y las mismas definiciones que la réplica de 2009. Sus resultados son una estimación con el diseño de Garganta y Gasparini, pero **no una réplica validada**, porque ese código no reproduce el resultado de 2009.
- Con la muestra de 2009 reproducida y la definición legal de formalidad, la AUH de 2009 no muestra efecto. Por lo tanto, los controles por PNC (pensión en el hogar e intensidad provincial de PNC) no tienen un efecto que explicar: el coeficiente se mantiene cerca de cero con y sin ellos.
- Con la población del paper, el nivel de PNC por invalidez de la provincia y su aumento entre *t* y *t+1* no se asocian con la formalización, con efectos fijos de provincia y de año (−0,1 y +0,2 pp por desvío estándar; p > 0,78). Tampoco en el grupo sin hijos (hoja `pnc_formalizacion`).
