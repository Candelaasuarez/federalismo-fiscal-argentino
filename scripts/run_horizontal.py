"""Reproduce todos los resultados del trabajo (análisis horizontal 2022 y auditoría de Porto 2010).
Uso, desde la carpeta proyecto_reproducible:  python scripts/run_horizontal.py
"""
from pathlib import Path
import sys, subprocess
ROOT = Path(__file__).resolve().parents[1]
PASOS = ['02_replica_porto/porto2010.py',          # valores publicados por Porto (2016) para 2010
         '02_replica_porto/build.py',              # integra las fuentes 2022 en una base de 24 jurisdicciones
         '02_replica_porto/horizontal_2022.py',    # capacidad, necesidad, disparidad, esfuerzo, Gini, sensibilidades
         '02_replica_porto/auditar_porto2010.py',  # auditoría de los cuadros publicados de 2010
         '02_replica_porto/cierre_metodologico.py']# escenario NBI por hogares y comparación homogénea
for paso in PASOS:
    print('\n>>>', paso, flush=True)
    r = subprocess.run([sys.executable, str(ROOT/'scripts'/paso)], cwd=str(ROOT))
    if r.returncode:
        raise SystemExit(f'Falló el paso {paso} (código {r.returncode})')
print('\nListo. Los resultados quedaron en salida/ y salida_horizontal/.')
