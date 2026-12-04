"""Construye el notebook a partir de las celdas de nb_a..nb_d.
Uso: python build_nb.py <salida.ipynb> [hasta_celda]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nbformat
from nb_a import CELLS_A
from nb_b import CELLS_B
from nb_c import CELLS_C
from nb_d import CELLS_D

INTERP_SVM = ("md", "**[COMPLETAR TRAS EJECUTAR] Interpretación del SVM.** Indicar qué C, gamma y umbral τ se eligieron, la exactitud del SVM sobre las detecciones de validación y por qué conviene un umbral alto (descarta detecciones dudosas, por ejemplo dedos o reflejos).")
INTERP_YOLO = ("md", "**[COMPLETAR TRAS EJECUTAR] Interpretación del entrenamiento de YOLO.** En qué época se estabiliza el mAP de validación, si hay sobreajuste (pérdida de validación que sube mientras baja la de entrenamiento), cuánto rindió el modelo con el 10 % de los datos y qué umbral de confianza se eligió.")
INTERP_RES = ("md", "**[COMPLETAR TRAS EJECUTAR] Lectura de la tabla y los gráficos.** Para cada condición, qué método gana y por cuánto (error de monto y % de fotos exactas), y cuánto cae cada uno respecto de C1.")
PREGUNTAS = ("md", "### 6.2 Respuestas a las preguntas del enunciado\n\n**[COMPLETAR TRAS EJECUTAR con la evidencia de las tablas anteriores]**\n\n1. **¿En qué condiciones funciona mejor el enfoque clásico?**\n2. **¿En qué condiciones funciona mejor el modelo profundo?**\n3. **¿Qué errores comete cada uno y por qué?** (matrices de confusión, ejemplos de la sección 7)\n4. **¿Qué enfoque recomendarían para una aplicación real y bajo qué restricciones?** (tiempo, hardware, datos, anotación)\n\nSi un método gana en todas las condiciones, no se inventan ventajas del otro: se dice si tiene ventajas en tiempo, recursos o datos necesarios, o que no las tiene.")

# posiciones: tras la celda del SVM (última de clásico) y tras el umbral de YOLO
b = list(CELLS_B)
i_svm = next(i for i, c in enumerate(b) if "Entrenamiento del clasificador SVM" in c[1])
b.insert(i_svm + 1, INTERP_SVM)
b.append(INTERP_YOLO)
c = list(CELLS_C)
i_tab = next(i for i, x in enumerate(c) if "Gráficos por condición" in x[1])
c.insert(i_tab + 1, INTERP_RES)
c.append(PREGUNTAS)
celdas = CELLS_A + b + c + CELLS_D
if len(sys.argv) > 2:
    celdas = celdas[: int(sys.argv[2])]

nb = nbformat.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (.venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
for tipo, src in celdas:
    nb.cells.append(nbformat.v4.new_markdown_cell(src) if tipo == "md" else nbformat.v4.new_code_cell(src))
nbformat.write(nb, sys.argv[1])
print("celdas:", len(nb.cells), "->", sys.argv[1])
for i, (t, s) in enumerate(celdas):
    print(i, t, s.strip().splitlines()[0][:90])
