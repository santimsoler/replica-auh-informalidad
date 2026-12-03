# La duplicación de la AUH y la informalidad laboral

**Réplica y extensión de Garganta y Gasparini (2015) para la duplicación de la Asignación Universal por Hijo de 2024**

Pablo Santiago Martínez Soler · Maestría en Economía Aplicada (FCE-UBA)

---

## Trabajo original

- Garganta, S. y Gasparini, L. (2012). *El impacto de un programa social sobre la informalidad laboral: el caso de la AUH en Argentina*. Documento de Trabajo CEDLAS N° 133. [PDF](https://www.cedlas.econo.unlp.edu.ar/wp/wp-content/uploads/doc_cedlas133.pdf)
- Garganta, S. y Gasparini, L. (2015). *The impact of a social program on labor informality: The case of AUH in Argentina*. Journal of Development Economics, 115, 99-110. [Repositorio CONICET](https://ri.conicet.gov.ar/handle/11336/45924)

## Pregunta

En enero de 2024 el gobierno nacional duplicó el monto de la Asignación Universal por Hijo (AUH); por el rezago de pago, el primer cobro con el monto nuevo fue en marzo. La AUH llega a los hogares de trabajadores informales y desocupados y se pierde al conseguir un empleo registrado, así que un aumento grande del beneficio podría desincentivar la formalización de quienes tienen hijos.

Garganta y Gasparini (2015) estimaron ese desincentivo para la creación de la AUH en 2009: con un diseño de diferencias en diferencias sobre la EPH encontraron una caída de 7 a 8 puntos en la probabilidad de formalizarse de los informales con hijos. Este repositorio:

1. intenta **replicar** ese resultado con sus mismos datos (EPH 2005-2011);
2. aplica **el mismo diseño** a la duplicación de 2024 (EPH 2019-2026);
3. agrega un análisis de **heterogeneidad provincial** con datos administrativos (SIPA/ANSES): si la duplicación afectó la formalidad, debería verse más donde la AUH pesa más;
4. controla por dos posibles confusores: el **recorte de transferencias** no automáticas a las provincias en 2024 y la evolución de las **pensiones no contributivas (PNC) por invalidez**.

## Resultados principales

**1. La duplicación de 2024 no muestra efecto sobre la formalización del grupo elegible.**

| Diferencias en diferencias, con hijos × post | Coeficiente | p | N |
|---|---|---|---|
| Versión estricta (diseño del paper), sin controles | +0,2 pp | 0,86 | 9.322 |
| Versión estricta, con controles | +0,3 pp | 0,79 | 9.322 |
| Versión estricta, sin desocupados | +0,2 pp | 0,90 | 7.939 |
| Versión ampliada (paneles T1 a T4), con controles | −0,4 pp | 0,67 | 14.645 |

No se rechazan las tendencias paralelas previas (versión estricta: F(2) = 0,87; p = 0,42). Tampoco hay salida diferencial hacia la inactividad. El event study trimestral muestra coeficientes negativos en 2024T3 y 2024T4 (−3,4 y −3,9 pp; p ≈ 0,1), pero no se sostienen: en 2025T1 vuelve a cero (+0,3 pp) y en 2025T2 (−2,8 pp) no es significativo (p = 0,22).

![Event study 2024](results/figuras/fig3_did_2024_event_study.png)

**2. Tampoco es más fuerte donde la AUH pesa más.**
- En la EPH, la triple diferencia con la cobertura de AUH de cada provincia da −0,3 pp por desvío estándar de cobertura (p = 0,85).
- En el empleo asalariado registrado privado (OEDE/SIPA), las provincias con un desvío estándar más de cobertura tienen 1,6% menos de empleo después de la duplicación, pero no es significativo (p de wild bootstrap = 0,36), y sacando la construcción baja a −0,5% (p = 0,67).

![Empleo provincial](results/figuras/fig5_empleo_provincial.png)

**3. El recorte fiscal no esconde ni fabrica el resultado.** Las transferencias no automáticas pasaron de 14,5% a 3,8% de la coparticipación entre 2023 y 2024. Al incluir la exposición de cada provincia a ese recorte, el coeficiente de la AUH casi no cambia (entre −1,3% y −2,1%, con p de *wild bootstrap* siempre mayor a 0,29).

**4. Las PNC por invalidez no se asocian con menos empleo formal.** En un panel provincial 2001-2025, más PNC por habitante se asocia con **más** aportantes privados (entre +3% y +6% por desvío estándar en las especificaciones MCO), aunque no de forma robusta: con el instrumento *shift-share* sobre población el efecto es casi nulo (+0,8%).

## Estado de la réplica de 2009

**La muestra se reproduce, el resultado no.** Con los datos de 2005-2011:
- el N (17.044 contra 16.635) y las características de tratados y controles quedan muy cerca de las del paper;
- el efecto de la AUH de 2009 no aparece: +0,5 pp (p = 0,64), contra −7,7 pp en el paper.

La diferencia está en el grupo de control. En el paper, la tasa de formalización de los informales sin hijos sube unos 11 puntos después de 2009. En los microdatos públicos se mantiene entre 5,6% y 8,4%, y con ninguna de las definiciones de formalidad probadas aparece un salto posterior a 2009 (el cambio va de −0,8 a +1,8 pp).

![Réplica 2009](results/figuras/fig2_replica_2009_coeficientes.png)

El detalle de lo probado y las preguntas pendientes para los autores está en la [nota técnica](docs/nota_tecnica_replica_2009.md). **Hasta resolver esa diferencia, los resultados de 2024 deben leerse como una estimación con el diseño de Garganta y Gasparini, no como una réplica validada.**

## Diseño

| Análisis | Datos | Especificación |
|---|---|---|
| Réplica 2009 | EPH 1er semestre 2005-2011 | Seis paneles anuales, una observación por persona; MCO con errores agrupados por hogar; probit; placebos 2007 y 2008 |
| Controles por PNC (2009) | EPH + BESS | Pensión en el hogar; PNC por invalidez provincial cada 100 habitantes (nivel, aumento e interacción con el tratamiento) |
| Duplicación 2024, versión estricta | EPH 1er semestre 2019-2026 | Igual a la réplica; sin paneles 2020-21 (pandemia); panel 2023-24 de transición, excluido o asignado a pre/post como robustez |
| Duplicación 2024, versión ampliada | EPH T1 a T4 2019-2026 | Paneles trimestrales clasificados según la fecha de la 2da observación respecto de marzo de 2024; event study |
| Heterogeneidad (EPH) | EPH + BESS | Triple diferencia con la cobertura de AUH (o el ingreso relativo) de la provincia; efectos fijos provincia × panel |
| Heterogeneidad (administrativa) | OEDE/SIPA 2004-2026 | Log del empleo registrado privado; efectos fijos provincia × trimestre del año y trimestre; exposición × post; un escalón por medida de la AUH (2009, 2011, 2015, 2020-21, 2024) |
| Canal fiscal | Presupuesto Abierto, RON, OEDE | Exposición a la AUH y al recorte de transferencias no automáticas en la misma regresión |
| PNC por invalidez | BESS | Panel provincial 2001-2025 con efectos fijos; rezagos, *lead*, tendencias y 2SLS *shift-share* |

En los paneles provinciales (24 jurisdicciones) los p-valores se calculan con *wild cluster bootstrap* (pesos Rademacher, nulo impuesto, 9.999 repeticiones), además de los errores agrupados por provincia.

## Datos

| Fuente | Contenido | Período |
|---|---|---|
| INDEC, EPH continua | Microdatos individuales y de hogares | 2005-2011 y 2019-2026T2 |
| Ministerio de Trabajo, OEDE (SIPA) | Asalariados registrados privados por provincia y rama | 1996T1-2026T1 |
| Secretaría de Seguridad Social, BESS por jurisdicción | Titulares de AUH (mayo de 2026), PNC por invalidez, aportantes privados | 1994-2026 |
| Ministerio de Economía, Presupuesto Abierto | Transferencias a provincias, partidas 5.7 y 5.8, devengado | 2010-2026 |
| Ministerio de Economía, DNAP | Recursos de origen nacional (coparticipación) | 2003-2025 |
| INDEC | Proyecciones de población por provincia | 2010-2040 |

Los datos no se versionan en el repositorio; `descargas/descargar_datos.py` los baja a `data/`.

## Cómo reproducir

```bash
pip install -r requirements.txt
python descargas/descargar_datos.py     # baja todas las fuentes a data/ (~120 MB)
python src/correr_todo.py               # corre los análisis y genera results/ (~10 minutos)
```

Para una corrida rápida de prueba: `N_BOOT=99 python src/correr_todo.py`.

## Estructura

```
descargas/descargar_datos.py          descarga de todas las fuentes
src/comun.py                          lectura de datos, armado de paneles EPH y estimadores
src/01_replica_gg_2009.py             réplica de Garganta y Gasparini + controles por PNC
src/02_diagnostico_definiciones_2009.py   definiciones legal y productiva de formalidad
src/03_did_2024.py                    duplicación 2024: versión estricta, ampliada y triple diferencia
src/04_panel_provincial.py            empleo registrado provincial: duplicación y medidas de la AUH
src/05_canal_fiscal.py                exposición a la AUH vs. recorte de transferencias
src/06_pnc_provincial.py              PNC por invalidez y empleo registrado
src/07_figuras.py                     figuras
results/                              tablas (xlsx y csv) y figuras
docs/nota_tecnica_replica_2009.md     detalle de la réplica de 2009
```

## Limitaciones

- La EPH no identifica a los beneficiarios de la AUH: el tratamiento es la elegibilidad potencial (tener hijos menores), como en el paper.
- La EPH cubre solo 31 aglomerados urbanos; en las provincias con un solo aglomerado, la información representa a la capital.
- La cobertura de AUH por provincia es de mayo de 2026, posterior a la duplicación.
- Con 24 provincias, los paneles administrativos tienen poca potencia; por eso se reportan p-valores de *wild bootstrap*.
- La duplicación coincidió con una recesión (2024). Los efectos fijos de tiempo la absorben en la medida en que afectó por igual a tratados y controles.

## Referencias

- Cameron, A. C., Gelbach, J. B. y Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414-427.
