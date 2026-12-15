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

| Con hijos × post (versión estricta = diseño del paper) | MCO | p | Efecto marginal probit | p | Efecto mínimo detectable | N |
|---|---|---|---|---|---|---|
| (1) Sin controles | +0,2 pp | 0,86 | +0,3 pp | 0,81 | 3,5 pp | 9.322 |
| (2) Controles + efectos fijos de panel y región | +0,2 pp | 0,88 | +0,2 pp | 0,84 | 3,4 pp | 9.322 |
| (3) Sin desocupados + sector y tamaño de empresa | +0,1 pp | 0,96 | −0,1 pp | 0,93 | 3,9 pp | 7.939 |
| Versión ampliada (paneles T1 a T4), especificación (2) | −0,5 pp | 0,61 | | | 2,8 pp | 14.645 |

- **Tendencias previas:** no se rechazan las tendencias paralelas (F(2) = 0,93; p = 0,40).
- **Inactividad:** no hay salida diferencial hacia la inactividad.
- **Event study trimestral:** da −3,5 y −4,1 pp en 2024T3 y 2024T4 (p ≈ 0,1), pero no se sostiene: 2025T1 vuelve a cero y 2025T2 (−3,0 pp) no es significativo.
- **Potencia:** con 80% de potencia, el diseño puede detectar efectos de 3,4 a 3,9 pp. Un efecto como el que el paper estimó para 2009 (−7,7 pp) se habría detectado.

![Event study 2024](results/figuras/fig3_did_2024_event_study.png)

**2. El resultado se sostiene en todas las robusteces y heterogeneidades del paper.**
- **Robusteces de los Cuadros 3 y 4:** 20% y 40% más pobre, 25-55 años, uno y tres hijos, matching, discontinuidad por edad del hijo menor y definición productiva de formalidad.
- **Heterogeneidades de los Cuadros 5 y 6:** situación laboral inicial, sexo, cantidad de hijos, y jefes frente a trabajadores secundarios.
- Ninguna estimación es negativa y significativa al 5%.
- Tampoco hay pase de trabajadores formales a la informalidad (Cuadro 7): +3,9 pp, p = 0,26.

![Robusteces 2024](results/figuras/fig7_did_2024_robusteces.png)

**3. Tampoco es más fuerte donde la AUH pesa más, ni en el hogar ni en la provincia.**
- **Hogar:** cuanto más pesa la AUH potencial en el ingreso del hogar, el efecto no se vuelve más negativo; el término de interacción da +1,0 pp por desvío estándar (p = 0,10), con el signo opuesto al esperado. Por cantidad de hijos no hay un patrón.
- **Provincia (EPH):** la triple diferencia con la exposición de la provincia no es significativa con ninguna medida (cobertura de AUH, menores en hogares sin empleo registrado antes de la duplicación, ingreso relativo).
- **Provincia (datos administrativos):** las provincias con más cobertura de AUH en 2026 muestran 1,6% menos de empleo registrado privado (OEDE/SIPA; p de *wild bootstrap* = 0,36). Con la exposición medida **antes** de la duplicación, en la EPH 2022-23, ese efecto desaparece (−0,1%, p = 0,91). El −1,6% parece reflejar causalidad inversa: donde cayó el empleo, más hogares pasaron a cobrar AUH. La tasa de informalidad provincial de la EPH tampoco sube en las provincias más expuestas, tampoco al restringirla a los asalariados privados.
- **Ponderando por población:** las regresiones provinciales se estiman también ponderando por la población de 2023, para que Buenos Aires pese más que Tierra del Fuego. No cambia la conclusión: −1,5% con la cobertura de AUH (p *wild* = 0,16) y −0,5% con la exposición previa (p = 0,69).
- **Empleo público provincial:** el resultado del OEDE es solo empleo privado. Agregar la planta ocupada de la administración pública de cada provincia (2017-2025) como control no cambia el coeficiente (−1,8% sin control, −1,9% con control, cobertura de AUH; −0,4% y −0,5% con la exposición previa; ninguno significativo). Sumar el empleo público provincial al privado tampoco (−1,4%, p *wild* = 0,10; −0,8% con la exposición previa, p = 0,41). El empleo público provincial cayó algo más en las provincias más expuestas después de 2024 (−1,7% a −2,0% por desvío estándar, p *wild* ≥ 0,14), lo que es coherente con el ajuste fiscal y no con la AUH. En la EPH, usar como resultado solo el empleo registrado en el sector privado da −0,5 pp (p = 0,70).

![Empleo provincial](results/figuras/fig5_empleo_provincial.png)

**4. El recorte fiscal no esconde ni fabrica el resultado.** Las transferencias no automáticas pasaron de 14,5% a 3,8% de la coparticipación entre 2023 y 2024. Al incluir la exposición de cada provincia a ese recorte, el coeficiente de la cobertura de AUH casi no cambia (entre −1,3% y −2,1%, con p de *wild bootstrap* siempre mayor a 0,29), y con la exposición previa queda en +0,2% (p = 0,87).

**5. Las PNC por invalidez no se asocian con menos empleo formal.** En un panel provincial 2001-2025, más PNC por habitante se asocia con **más** aportantes privados (entre +3% y +6% por desvío estándar en las especificaciones MCO), aunque no de forma robusta: el instrumento *shift-share* da +3,0% (p = 0,04) con la base de asalariados de 2003 y +0,8% (p = 0,82) con la base de población. Ponderando por población, la asociación positiva es más precisa (+4,8% por desvío estándar, p *wild* = 0,02).

**6. Tampoco aparece un efecto de la suma de beneficios incompatibles con el empleo formal (AUH + PNC).** En la duplicación de 2024, la exposición a AUH + PNC por habitante da −1,7% sin ponderar (p *wild* = 0,26) y −1,5% ponderando por población (p = 0,09). Las PNC de 2023 por habitante (previas a la duplicación), ponderadas, dan −1,3% (p = 0,09). Pero entre provincias, AUH y PNC por habitante tienen una correlación de 0,91, y al incluirlas juntas ninguna es significativa: con este diseño no se pueden separar. Las bajas de PNC de 2023-2025 fueron chicas (−2,3% en el país), así que ese contraste informa poco.

Con la población del paper (informales y desocupados pobres de la EPH, deciles 1-3), la formalización tampoco cae más después de 2024 donde hay más AUH + PNC por habitante: −0,4 pp por desvío estándar (p = 0,61; con hijos −0,5, sin hijos +0,1), ni con las PNC solas (−0,4 pp, p = 0,55). En 2005-2011, con la misma población, ni el nivel de PNC de la provincia ni su aumento año a año se asocian con la formalización (efectos de −0,1 y +0,2 pp por desvío estándar, p > 0,78), tampoco en el grupo sin hijos, que es el que en el paper explica el resultado.

**7. La expansión de las PNC tampoco frenó el empleo registrado de las provincias donde más crecieron (DiD con ventana móvil).** Las PNC por invalidez se multiplicaron por 13 entre 2003 y 2015. La expansión fue gradual: la tasa de crecimiento más alta es la de 2009 (+41%), el mayor aumento en cantidad es el de 2011, y en casi todas las provincias el mayor salto se da entre 2010 y 2012. Para cada corte entre 2003 y 2015 se compararon los 8 (y 12) trimestres anteriores y posteriores, entre las 6 provincias con mayor aumento de cobertura y las 6 con menor aumento (inferencia por aleatorización sobre las 924 asignaciones posibles). Con los cortes de la etapa de mayor expansión (2008-2012), el empleo registrado de las provincias tratadas crece **más**, no menos, que el del control (entre −0,3% y +6,7%). Ningún corte de esa etapa da un coeficiente negativo significativo. El pico positivo de 2008-2009 coincide con la crisis internacional, que golpeó más a la Patagonia, Santa Fe y la Ciudad. La serie sigue el ciclo regional, no el calendario de las PNC.

![PNC ventana móvil](results/figuras/fig8_pnc_ventana_movil.png)

**8. En la población de bajos ingresos, más PNC se asocia con menos empleo formal, pero el efecto no es significativo y no aparece en la reexpansión.** Personas de 18 a 64 años de los deciles 1-3 (EPH, primer semestre, 2004-2025 sin 2020; 2016 solo segundo trimestre), por provincia y año. Una PNC más cada 100 habitantes se asocia con entre −0,20 y −0,38 pp de empleo formal sobre población (entre −0,45 y −0,85 pp por desvío estándar), con p de *wild bootstrap* entre 0,04 y 0,21, controlando por el VAB provincial de la CEPAL (total, predicho por la estructura sectorial o de sectores exógenos) y por región × año. Con tendencias provinciales baja a −0,07 (p = 0,82). Sacando una provincia por vez va de −0,13 a −0,35; sin Santiago del Estero, −0,34. Por etapas: −0,24 en la expansión 2004-2015 (p = 0,16) y +1,09 en la reexpansión 2019-2024 (p = 0,18); en diferencias largas, −0,40 en 2004-2015 (p = 0,20) y 0,00 en 2019-2024. Quienes cobran una pensión tienen 2% de empleo formal, frente a 17% de quienes no la cobran.

**9. Las 5 provincias con más PNC frente a las 5 con menos.** Tratadas: Santiago del Estero, Chaco, Formosa, Misiones y Corrientes (de 0,5 a 7,0 PNC cada 100 habitantes entre 2004 y 2024). Control: Tierra del Fuego, CABA, Santa Cruz, Santa Fe y Chubut (de 0,2 a 1,1). En la población de bajos ingresos de 18 a 64 años, la brecha de empleo formal frente a 2004, controlando por el VAB predicho, es de −1,6 pp en la expansión 2005-2015 (p por aleatorización 0,14), −2,0 en la meseta 2016-2019 (p 0,14) y −4,3 en 2021-2025 (p 0,05). Año por año, la brecha se abre al final de la expansión (−2,4 pp en 2014, p 0,05; −4,0 en 2015, p 0,02) y se mantiene en torno a −2 en la meseta. El salto de 2021-2022, cuando las PNC no cambiaron, sugiere un efecto de la pandemia; sin esos años, el último tramo da −3,4 (p 0,08). No hay años anteriores a 2004 para comprobar tendencias previas. Los pensionados de las tratadas no trabajan más en negro que los del control (−4,2 pp, p = 0,09).

![PNC grupos](results/figuras/fig9_pnc_grupos.png)

**10. Con las 24 provincias, donde más crecen las PNC crece algo menos el empleo formal de los pobres durante la expansión, pero solo es significativo dentro de cada región.** Para cada ventana de 3 o 5 años se relaciona el cambio del empleo formal de los pobres de 18 a 64 años con el cambio de las PNC cada 100 habitantes, controlando por el VAB predicho. En las ventanas de la expansión (2004-2015) el coeficiente es negativo en 13 de 16, pero ninguna ventana es significativa por sí sola. Apilando las ventanas de la expansión: −0,2 pp con efectos fijos de ventana (p *wild* 0,26 y 0,34), −0,28 ponderando por casos de la EPH (p 0,11 y 0,09) y entre −0,57 y −0,73 comparando provincias de la misma región (p 0,09 y 0,01). Con efectos fijos de provincia, que absorben la tendencia propia de cada una, baja a −0,05 o −0,18 (p > 0,74).

![PNC crecimiento](results/figuras/fig10_pnc_crecimiento_ventana.png)

**11. El efecto conjunto de PNC y AUH tampoco es significativo, y casi todo lo que aparece viene de las PNC.** Para la AUH no hay serie histórica de titulares por provincia; se usan los hogares elegibles cada 100 habitantes medidos con la EPH 2008, antes de su creación (correlación de 0,86 con los titulares efectivos de 2026), interactuados con el inicio en 2010 y con la duplicación de 2024. Sobre el empleo formal de los pobres de 18 a 64 años, con el VAB predicho: PNC −0,23 pp por beneficiario cada 100 habitantes (p *wild* 0,20), AUH −0,02 (p 0,94), duplicación −0,21 (p 0,72); prueba conjunta PNC = AUH = 0, p = 0,31. El índice conjunto (PNC + AUH cada 100 habitantes) da −0,14 (p 0,28). El efecto implícito entre 2004 y 2015 va de −2,0 pp en Santiago del Estero a −0,2 pp en Tierra del Fuego y CABA; nueve décimas partes corresponden a las PNC. Con los titulares efectivos de AUH de mayo de 2024 (edición anterior del BESS por jurisdicción, recuperada del archivo de Internet) el resultado es el mismo: PNC −0,30 (p 0,13), AUH +0,06 (p 0,89), prueba conjunta p = 0,21.

## Estado de la réplica de 2009

**Réplica exacta con la base de los autores.** Santiago Garganta compartió la base de análisis y el do-file enviados al *Journal of Development Economics* (base también publicada en Mendeley Data, doi 10.17632/g393dywzgw.1). Con ellos, [`src/00_replica_exacta_autores.py`](src/00_replica_exacta_autores.py) reproduce el Cuadro 3: −0,0765 (N = 16.635), −0,0693 (paper −0,0695) y −0,0833 (paper −0,0821, N = 13.777).

**Por qué no se reproducía con las bases del INDEC.** Emparejando a cada persona de la base de los autores con la EPH (98% encontradas):

- **Definición de formalidad.** Los asalariados son formales si tienen descuento jubilatorio (`PP07H` = 1), igual que en la réplica (salvo los que aportan por sí mismos, `PP07I`, que los autores cuentan como informales). La diferencia está en los **cuentapropistas**: los autores clasifican como formales a los que ganan más que un umbral en la ocupación principal (`P21`), que sube de unos 580 pesos en 2005 a 1.450 en 2011 (separa formales de informales en 96% a 99% de los casos). La réplica los trataba a todos como informales, porque la EPH no les pregunta si aportan.
- **Muestra y ponderadores.** Bases semestrales armonizadas del CEDLAS, con ponderadores semestrales; pobres = percentiles 1 a 30 del ingreso per cápita familiar; sin personas con discapacidad ni con educación superior; se incluyen los trabajadores sin salario y se excluyen los patrones.

**Qué explica el efecto.** De los −8,0 pp del efecto (MCO ponderado), **−2,0 pp** (ee 1,0; p = 0,05) corresponden a pasar a un empleo asalariado registrado y **−5,9 pp** (ee 2,6; p = 0,03) a pasar a ser cuentapropista con ingresos por encima del umbral. El salto del grupo sin hijos después de 2009 (+9,6 pp) viene sobre todo de los cuentapropistas (+7,7 pp). Con la definición de registro (descuento jubilatorio), el efecto es de unos −2 pp, cerca de lo que da la réplica con las bases del INDEC y ponderadores (−2,2 a −2,9 pp).

El detalle está en la [nota técnica](docs/nota_tecnica_replica_2009.md).

## Efecto sustitución por provincia: dependientes + monotributistas (2023-2026)

Con los aportantes por régimen y provincia del BESS (mayo de 2023, 2024, 2025 y 2026; [`src/15_sustitucion_registro_provincias.py`](src/15_sustitucion_registro_provincias.py)), el registro privado (dependientes privados + casas particulares + monotributistas) cae en proporciones parecidas en las provincias pobres y en las ricas: entre mayo de 2023 y mayo de 2026, −8,7% en Santiago del Estero, Chaco, Formosa, Misiones y Corrientes y −8,1% en Tierra del Fuego, CABA, Santa Cruz, Santa Fe y Chubut. En logaritmos la diferencia en diferencias es +0,7% (p por aleatorización = 0,85), y con exposiciones continuas (menores sin empleo registrado, PNC o titulares de AUH por habitante) va de −1,2% a +1,5% por desvío estándar (p *wild* ≥ 0,30). El monotributo por separado tampoco muestra efecto en logaritmos. Lo único que cae más en las provincias pobres es el monotributo social (−0,7 cada 100 habitantes, p = 0,01), pero por el reempadronamiento de 2025, que redujo los aportantes de 688 mil a 240 mil en todo el país.

**Serie larga 2003-2025** ([`src/16_sustitucion_serie_larga.py`](src/16_sustitucion_serie_larga.py), figura 11). Dependientes privados por habitante (ANSES y OEDE/SIPA) y, para el monotributo, la recaudación del componente impositivo por provincia (ARCA, anuarios 2014-2024; no hay serie pública de cantidad de monotributistas por provincia antes de 2023, así que se usa en logaritmos con efectos fijos de año). En ninguno de los tres saltos el registro privado cae en las provincias pobres frente a las ricas. En el lanzamiento de la AUH la brecha sube 8% (p por aleatorización 0,06-0,09), pero el salto ocurre en 2009, antes de los primeros pagos, por la recesión que golpeó a las provincias petroleras y agrícolas; con región × año desaparece (p ≥ 0,29). Con la Tarjeta Alimentar la brecha sube +1,7% a +2,2% (p 0,08-0,09). Con la duplicación, −1,1% a −1,3% (p 0,72-0,78): una baja en 2024 que se recupera en 2025. Entre 2008 y 2023 las provincias pobres ganaron 24% de registro privado por habitante relativo a las ricas, sin quiebres en las fechas de los saltos.

## Tarjeta Alimentar y rediseño de la EPH

**Rediseño del cuestionario.** Las bases de la EPH desde 2024T1 traen el ingreso por AUH y Asignación por Embarazo *incluida la Tarjeta Alimentar* (`V5_01_M`), otras pensiones como discapacidad, madre de 7 hijos o PUAM (`V2_03_M`) y, para los independientes, si aportaron como monotributistas, monotributistas sociales o autónomos (`PP05I`). Con eso `comun.py` define `registro` (asalariado con descuento jubilatorio o independiente que aporta como monotributista o autónomo; solo desde 2024), `monotributo_social`, `cobra_auh` y `cobra_otra_pension`. Como esas bases ya no traen `V2_M` ni `V5_M`, se reconstruyen sumando sus componentes (antes de esta corrección la pensión en el hogar figuraba en cero desde 2024; los resultados de los scripts 03 y 09 a 12 se recalcularon).

**Cuánto aumentó el ingreso por transferencias de los hogares elegibles** ([`src/14_tarjeta_alimentar_eph.py`](src/14_tarjeta_alimentar_eph.py); hogares con menores, sin miembros registrados, deciles 1-3, entre los que declaran el subsidio):

| Etapa | Subsidio en canastas básicas totales | Subsidio / AUH teórica | Peso en el ingreso familiar |
|---|---|---|---|
| 2016-2019 (sin Tarjeta) | 0,47 | 0,83 | 28% |
| 2020-2023 (con Tarjeta) | 0,60 | 1,36 | 37% |
| 2024-2026 (duplicación) | 0,64 | 1,12 | 37% |

La Tarjeta Alimentar subió el subsidio declarado de 0,83 a 1,36 veces la AUH teórica (de 1,00 a 1,68 en hogares con un hijo) y su peso en el ingreso familiar de 28% a 37%. La duplicación de 2024 recuperó el valor real perdido en 2023 (de 0,55 a 0,70 canastas entre 2023T2 y 2024T4), pero no aumentó el peso de las transferencias en el ingreso familiar respecto de 2020-2023.

## Dosis real de la AUH (AUH / canasta básica total)

[`src/13_auh_dosis_canasta.py`](src/13_auh_dosis_canasta.py) usa la variación en el tiempo del valor real de la AUH: el monto por hijo pasó de 0,25 canastas básicas totales del adulto equivalente en 2016-2017 a 0,14 a fines de 2023 y a 0,29 en 2025. Con 22 paneles trimestrales 2016-2026 (sin los de la pandemia):

- **Interacción con hijos × dosis, con efectos fijos de panel:** cerca de cero con la definición legal (−0,1 pp por cada 0,1 canasta, p = 0,93) y −1,7 pp con la de los autores (p = 0,28); con `PONDERA`, positiva y no significativa.
- **Serie de brechas por panel:** la correlación entre la brecha (con hijos − sin hijos) y la dosis es −0,28 (legal) y −0,33 (autores); la pendiente, −2,3 y −3,7 pp por cada 0,1 canasta (p = 0,13 y 0,14). El promedio móvil de 4 paneles se vuelve negativo recién después de la duplicación (de 2024T3 en adelante: hasta −2,9 pp con la definición legal y −4,2 con la de los autores), pero en 2016-2017, con una dosis parecida, la brecha era positiva.

**¿El umbral de los autores sigue a la canasta básica?** No a la oficial. En 2005-2006 el umbral queda en 580-600 pesos mientras la canasta básica total del adulto equivalente sube de 250 a 291 pesos (cociente de 2,3 a 2,1), y entre 2006 y 2011 el umbral se multiplica por 2,4 mientras la canasta alimentaria oficial lo hace por 1,6.

## Definición calibrada con monotributistas (`FORMALIDAD=calib`)

Formal = asalariado con descuento jubilatorio (privado o público, de cualquier caja, incluidos provinciales y municipales) o cuentapropista entre los de mayor ingreso de su provincia hasta completar la cantidad de monotributistas que le corresponde. Patrones excluidos, como en Garganta y Gasparini.

- **Monotributistas por provincia** (`comun.monotributistas_provincia`): el total nacional de cotizantes monotributistas a diciembre (boletines de Seguridad Social de AFIP/ARCA, 2003-2024; excluye a quienes además aportan como dependientes o autónomos, es decir, el monotributo como ocupación principal) se reparte con la participación de cada provincia en la recaudación del monotributo (ARCA, 2014-2024), calibrada con los conteos de ANSES por provincia de 2023-2024 (correlación 0,98 entre participación en la recaudación y en la cantidad; error medio fuera de muestra de 0,14 puntos de participación). En 2025-2026 se usan los conteos de ANSES.
- **Cupo en la EPH** (`comun._formal_calibrada`): monotributistas del trimestre (interpolados entre diciembres) sobre cuentapropistas estimados de la provincia (tasa de los aglomerados × población provincial). Son formales los cuentapropistas de mayor P21 hasta esa fracción; CABA y Buenos Aires se calibran juntas por el domicilio fiscal. Variante `CALIB_PP07I=1`: los asalariados que facturan cuentan como formales y se descuentan del cupo.
- **Validación** ([`src/18_validacion_definicion_calibrada.py`](src/18_validacion_definicion_calibrada.py)): contra lo que declaran los independientes en la EPH rediseñada (2024-2026), la fracción provincial de cuentapropistas formales tiene correlación 0,80 con la declarada (umbral de los autores: 0,48). A nivel individual acierta en el 69,5% de los casos (autores: 67,2%), pero solo clasifica como formal al 52,5% de los que declaran aportar: el canal cuentapropista sigue midiendo, en parte, ingreso.

**Resultados** ([`src/17_gg_ventana_movil.py`](src/17_gg_ventana_movil.py), figura 12): especificación (2) de G&G por evento, con control de crecimiento del producto provincial (VAB CEPAL 2004-2024; 2025 y 2026 con el PIB nacional, +4,4% y +2,2%) y su interacción con el grupo tratado. Se excluyen los paneles que empiezan en 2020 y 2021 (pandemia y políticas de emergencia). Post (a): como G&G, con el panel que cruza la fecha; post (b): solo paneles enteramente posteriores. En pp; ponderado con PONDERA.

| Evento | Post | Total | Asalariado | Cuentapropista |
|---|---|---|---|---|
| AUH (nov-2009) | (a) 2009-10 | −3,9 (p 0,13) | −1,3 | −2,6 (p 0,14) |
| | (b) 2010-11 | −1,2 (p 0,66) | −0,7 | −0,4 |
| AF monotributistas (may-2016) | 2016-17 | +1,9 (p 0,46) | +3,1 (p 0,10) | −1,2 |
| Tarjeta Alimentar (dic-2019) | (b) 2022 | −3,6 (p 0,24) | −0,1 | −3,5 (p 0,16) |
| Duplicación sin SUAF (ene-2024) | (a) 2023-24 | −0,6 (p 0,85) | −3,1 (p 0,14) | +2,5 (p 0,22) |
| | (b) 2024-25 | −0,9 (p 0,77) | −3,3 (p 0,13) | +2,4 (p 0,28) |

Sin el control de crecimiento, el efecto de 2009 con el panel que cruza es −5,9 (p 0,02); el control se lleva un tercio y lo deja sin significancia, y con paneles enteramente posteriores desaparece.

El panel 2015→2016, que cruza el decreto 593/2016, no existe: INDEC cambió el código de vivienda en 2016 y la base 2015 no trae fecha de nacimiento para emparejar hogares. Réplica 2009 completa con la definición nueva: `results/01_replica_gg_2009_def_calib.xlsx`; duplicación 2024: `results/03_did_2024_def_calib.xlsx` (+1,2 pp, p 0,42).

## Ejercicio: todo con la definición de formalidad de los autores

Con `FORMALIDAD=gg`, todos los scripts usan la definición de Garganta y Gasparini (asalariado con descuento jubilatorio o cuentapropista con ingreso de la ocupación principal por encima del umbral; los patrones quedan fuera de la muestra) y guardan los resultados con el sufijo `_def_gg`. Fuera de 2005-2011 el umbral se aproxima por su posición en la distribución: el ingreso que deja por debajo al 25,5% de los ocupados, su promedio en 2010-2011 (150.000 pesos en 2024T1, 380.000 en 2025T1).

- **Duplicación 2024:** sin efecto. Diferencia en diferencias −0,5 pp (p = 0,78) sin ponderar y +1,8 (p = 0,52) con `PONDERA`; versión ampliada −0,7 (p = 0,63). El panel 2025-26 da −4,9 pp (p = 0,07), sin que el resto del período posterior acompañe. La triple diferencia por provincia y la informalidad provincial tampoco muestran efecto.
- **PNC en la población de bajos ingresos:** en el panel con todos los años el efecto se debilita (−0,11 pp por PNC cada 100 habitantes, p = 0,44), pero en la expansión 2004-2015 se vuelve significativo (−0,37, p *wild* = 0,02; diferencia larga −0,53, p = 0,06) y las ventanas de crecimiento son más negativas (entre −0,29 y −0,70; p entre 0,04 y 0,13, salvo con efectos fijos de provincia). En el 5 contra 5 la brecha de la expansión se mantiene (−1,6 pp, p = 0,18) pero se achica en la meseta (−0,5). PNC + AUH: sin efecto conjunto (p = 0,54).
- **Pensionados:** con esta definición, los pensionados de las provincias con más PNC trabajan menos en negro (−5,3 pp, p = 0,03) que los del control.

## Diseño

| Análisis | Datos | Especificación |
|---|---|---|
| Réplica 2009 | EPH 1er semestre 2005-2011 | Seis paneles anuales, una observación por persona; MCO y efecto marginal de un probit (Puhani, 2012), errores agrupados por hogar; placebos como en el Cuadro 4 del paper |
| Controles por PNC (2009) | EPH + BESS | Pensión en el hogar; PNC por invalidez provincial cada 100 habitantes (nivel, aumento e interacción con el tratamiento) |
| Duplicación 2024, versión estricta | EPH 1er semestre 2019-2026 | Mismas especificaciones (1)-(3) y controles que el paper. Decisiones propias: sin paneles 2020-21 (pandemia); panel 2023-24 de transición, excluido o asignado a pre/post como robustez |
| Duplicación 2024, robusteces | EPH | Cuadros 3 a 7 del paper: 20% y 40% más pobre, 25-55 años, 1 y 3 hijos, matching, discontinuidad (hijo menor de 16-17 contra 19-21 años), heterogeneidad por situación laboral, sexo, hijos y jefe; formales que pasan a la informalidad; definición productiva |
| Duplicación 2024, versión ampliada | EPH T1 a T4 2019-2026 | Paneles trimestrales clasificados según la fecha de la 2da observación respecto de marzo de 2024; event study |
| Dosis en el hogar | EPH + monto de la AUH | Peso de la AUH potencial (monto × hijos, hasta 5) en el ingreso total del hogar, estandarizado por panel; cantidad de hijos |
| Heterogeneidad provincial (EPH) | EPH + BESS | Triple diferencia con tres medidas de exposición (cobertura de AUH 2026; menores en hogares sin empleo registrado, EPH 2022-23; ingreso relativo); efectos fijos provincia × panel; errores por hogar y por provincia |
| Heterogeneidad provincial (administrativa) | OEDE/SIPA 2004-2026; EPH | Log del empleo registrado privado y tasa de informalidad provincial; efectos fijos provincia × trimestre del año y trimestre; exposición × post; un escalón por medida de la AUH (2009, 2011, 2015, 2020-21, 2024) |
| Empleo público provincial | DNAP (planta ocupada de la APNF provincial) 2017-2025, OEDE | Control por log del empleo público provincial; empleo privado + público provincial; empleo público provincial como resultado |
| PNC, DiD con ventana móvil | BESS (PNC por invalidez 2001-2025), OEDE trimestral 2001-2016 | 6 provincias con mayor aumento de cobertura contra 6 con menor aumento, y la intensidad en las 24; un corte por trimestre, ventanas de 8 y 12 trimestres; inferencia por aleatorización |
| Canal fiscal | Presupuesto Abierto, RON, OEDE | Exposición a la AUH y al recorte de transferencias no automáticas en la misma regresión |
| PNC por invalidez | BESS | Panel provincial 2001-2025 con efectos fijos; rezagos, *lead*, tendencias y 2SLS *shift-share* |

En los paneles provinciales (24 jurisdicciones) los p-valores se calculan con *wild cluster bootstrap* (pesos Rademacher, nulo impuesto, 9.999 repeticiones), además de los errores agrupados por provincia. El efecto mínimo detectable es 2,8 veces el error estándar (80% de potencia, 5% a dos colas).

## Datos

| Fuente | Contenido | Período |
|---|---|---|
| INDEC, EPH continua | Microdatos individuales y de hogares | 2005-2011 y 2019-2026T2 |
| Ministerio de Trabajo, OEDE (SIPA) | Asalariados registrados privados por provincia y rama | 1996T1-2026T1 |
| Ministerio de Economía, Dirección Nacional de Asuntos Provinciales | Planta ocupada de la administración pública no financiera de cada provincia | 1987-2025 (se usa 2017-2025 por el cambio metodológico) |
| Secretaría de Seguridad Social, BESS por jurisdicción | Titulares de AUH (mayo de 2026), PNC por invalidez, aportantes privados | 1994-2026 |
| datos.gob.ar (serie 165.1_AAUH_0_0_3) | Monto mensual de la AUH, promedio anual | 2010-2025 |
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
src/00_replica_exacta_autores.py      replica exacta con la base y el do-file de los autores
src/01_replica_gg_2009.py             réplica de Garganta y Gasparini + controles por PNC
src/02_diagnostico_definiciones_2009.py   definiciones legal y productiva de formalidad
src/03_did_2024.py                    duplicación 2024: estricta, ampliada, robusteces, heterogeneidad, dosis
src/04_panel_provincial.py            empleo e informalidad provincial: duplicación y medidas de la AUH
src/05_canal_fiscal.py                exposición a la AUH vs. recorte de transferencias
src/06_pnc_provincial.py              PNC por invalidez y empleo registrado
src/08_pnc_ventana_movil.py           PNC: diferencias en diferencias con ventana movil
src/09_pnc_bajos_ingresos.py          PNC y empleo formal de la poblacion de bajos ingresos (EPH + VAB CEPAL)
src/10_pnc_grupos.py                  5 provincias con mas PNC vs. 5 con menos: event study y mecanismo
src/11_pnc_crecimiento_ventana.py     crecimiento de PNC y de empleo formal de los pobres, ventanas moviles
src/12_pnc_auh_conjunto.py            efecto conjunto de PNC y AUH sobre el empleo formal de los pobres
src/13_auh_dosis_canasta.py           dosis real de la AUH (AUH / canasta basica total) y formalizacion
src/14_tarjeta_alimentar_eph.py       ingreso por AUH + Tarjeta Alimentar en la EPH por hogar
src/15_sustitucion_registro_provincias.py  dependientes + monotributistas por provincia, 2023-2026
src/16_sustitucion_serie_larga.py          sustitución por provincia 2003-2025: AUH, Tarjeta Alimentar y duplicación
src/17_gg_ventana_movil.py                 G&G en ventana móvil 2007-2025 (total, asalariado, cuentapropista)
src/18_validacion_definicion_calibrada.py  definición calibrada vs. monotributo declarado en la EPH 2024-2026
src/07_figuras.py                     figuras
results/                              tablas (xlsx y csv) y figuras
docs/nota_tecnica_replica_2009.md     detalle de la réplica de 2009
```

## Limitaciones

- La EPH no identifica a los beneficiarios de la AUH: el tratamiento es la elegibilidad potencial (tener hijos menores), como en el paper.
- La EPH cubre solo 31 aglomerados urbanos; en las provincias con un solo aglomerado, la información representa a la capital.
- La cobertura de AUH por provincia del BESS es de mayo de 2026, posterior a la duplicación; por eso se usa también una exposición previa construida con la EPH 2022-23 (correlación de 0,79 con la anterior).
- Con 24 provincias, los paneles administrativos tienen poca potencia; por eso se reportan p-valores de *wild bootstrap*.
- No hay series de empleo municipal por provincia, y el empleo público provincial es anual. El empleo público nacional, el monotributo y el servicio doméstico registrado no están en el resultado del OEDE.
- La duplicación coincidió con una recesión (2024). Los efectos fijos de tiempo la absorben en la medida en que afectó por igual a tratados y controles.

## Referencias

- Puhani, P. A. (2012). The treatment effect, the cross difference, and the interaction term in nonlinear "difference-in-differences" models. *Economics Letters*, 115(1), 85-87.
- Cameron, A. C., Gelbach, J. B. y Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414-427.
