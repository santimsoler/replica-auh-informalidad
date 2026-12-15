# -*- coding: utf-8 -*-
"""Corre todos los analisis en orden y genera results/ (tarda ~10 minutos con N_BOOT=9999)."""
import os
import runpy
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
for s in ["00_replica_exacta_autores.py", "01_replica_gg_2009.py", "02_diagnostico_definiciones_2009.py", "03_did_2024.py",
          "04_panel_provincial.py", "05_canal_fiscal.py", "06_pnc_provincial.py", "08_pnc_ventana_movil.py", "09_pnc_bajos_ingresos.py", "10_pnc_grupos.py", "11_pnc_crecimiento_ventana.py", "12_pnc_auh_conjunto.py", "13_auh_dosis_canasta.py", "14_tarjeta_alimentar_eph.py", "15_sustitucion_registro_provincias.py", "16_sustitucion_serie_larga.py", "17_gg_ventana_movil.py", "18_validacion_definicion_calibrada.py", "19_gg_elegibles.py", "20_gg_exacto_eventos.py", "21_auh_valor_absoluto_relativo.py", "22_efecto_ingreso_sustitucion_ventana.py", "23_pendientes_eventos_ventana.py", "24_informalidad_stock_flujos.py", "25_ramas_actividad.py",
    "26_control_cemento.py", "27_filtracion_construccion.py", "28_percepcion_construccion_comercio.py", "29_umbral_formalidad_por_rama.py", "30_inscripcion_ml.py", "31_inscripcion_modelos.py", "32_pnc_transiciones_gg.py", "33_pnc_5_vs_5_transiciones.py", "34_pnc_intra_region.py", "35_pnc_alberto_smvm.py", "36_pnc_exposicion_aglomerado.py", "37a_censos_procesar.py", "37b_pnc_censos_departamentos.py", "38_pnc_crecimiento_previo.py", "39_pnc_mecanismo_heterogeneidad.py", "40_pnc_eph_exposicion_censal.py", "41_pnc_empleo_departamental_2014_2023.py", "42_pnc_salario_local.py", "43a_censos_hogares_hijos.py", "43b_auh_departamentos.py", "07_figuras.py"]:
    print("\n" + "=" * 90 + "\n" + s + "\n" + "=" * 90)
    runpy.run_path(os.path.join(AQUI, s), run_name="__main__")
