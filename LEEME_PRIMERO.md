# Trabajo final: ¿Cuánto dinero hay en la foto?
## Paquete de continuación (estado al 28-nov-2026, 22:50; actualizado el 29-nov-2026 tras la ejecución final en GPU)

Proyecto del curso *Procesamiento de Imágenes 2026-2*: comparar un enfoque **clásico** (Hough + color/tamaño + SVM) y uno **profundo** (YOLO11n con *fine-tuning*) para calcular el **monto total de un grupo de monedas** en una foto. Corresponde a la alternativa 14 del enunciado (conteo de piezas pequeñas sobre una mesa).

El trabajo se pausó en una laptop sin GPU, donde YOLO tardaba ~8 min por época. Este paquete trae todo lo necesario para terminarlo en una computadora con GPU.

---

## 1. Estado

| Parte | Estado |
|---|---|
| Dataset, exploración y control de calidad | ✅ Hecho y verificado |
| Particiones sin fuga (por bloque de captura) | ✅ Hecho y verificado (0 gemelas en prueba; 41 con una partición aleatoria) |
| Método clásico (Hough + SVM), ajustado en validación | ✅ Hecho; resultados finales en la tabla de abajo |
| Notebook completo (52 celdas, secciones 1–8 del enunciado) | ✅ Escrito y probado de punta a punta (corrió sin errores en 9,6 min con un YOLO a medio entrenar) |
| Entrenamiento de YOLO (20 épocas) + YOLO con 10 % de datos | ✅ Hecho en una RTX 3050 Laptop (27,5 + 4,8 min); pesos en `pesos/`, registros en `runs/` |
| Ejecución final del notebook con YOLO completo | ✅ Hecha, sin errores; resultados del clásico idénticos a la tabla de abajo |
| Textos marcados **[COMPLETAR TRAS EJECUTAR]** en el notebook (5 celdas Markdown) | ✅ Completados, junto con las conclusiones y la recomendación (sección 8) |
| Nombres de los integrantes (`[Integrante 1]`…) en la primera celda | ⏸️ Pendiente |
| Informe del proceso | ✅ 12 de 12 secciones escritas (ver `informe_proceso.md`) |

---

## 2. Cómo terminarlo en la computadora con GPU

1. Descomprimir esta carpeta y abrir una terminal dentro de `monedas_trabajo_final/`.
2. Crear un entorno (Python 3.10 o superior):
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   ```
3. Instalar PyTorch **con CUDA** (ver https://pytorch.org/get-started/locally/) y comprobar la GPU:
   ```bash
   pip install torch torchvision      # Linux; en Windows: --index-url https://download.pytorch.org/whl/cu126
   python -c "import torch; print(torch.cuda.is_available())"     # debe imprimir True
   ```
4. Instalar el resto: `pip install -r requirements.txt`
5. Abrir `monedas_clasico_vs_profundo.ipynb` (Jupyter o VS Code) **desde esta carpeta** y ejecutar todo (*Run All*). El notebook:
   - **descarga solo** el dataset de Kaggle (~1 GB, sin cuenta). Sin internet, copiar `br-coins.zip` a `data/raw/`; en la laptop original está en `imagenes_final/data/raw/br-coins.zip`;
   - **detecta la GPU solo** (`DISPOSITIVO`);
   - como `pesos/` no trae los modelos entrenados, **entrena automáticamente** los dos YOLO (100 % y 10 % de los datos; con GPU, del orden de minutos) y guarda los pesos y registros en `pesos/` y `runs/`;
   - después evalúa ambos métodos en todas las condiciones y genera las figuras en `figuras/`.
6. Completar las 5 celdas **[COMPLETAR TRAS EJECUTAR]** con las cifras obtenidas, poner los nombres de los integrantes y guardar el notebook con las salidas.
7. Terminar el informe: completar las secciones pendientes de `informe_proceso.md` (resumen, método clásico, método profundo, evaluación, explicabilidad y guion de la exposición).

**Si algo falla:**
- **Windows y el entrenamiento se cuelga o se queda sin memoria:** el notebook ya usa `workers=0` en `CONFIG_YOLO` (con 4 procesos se agotó la memoria virtual de Windows; ver el problema 11 del informe).
- **Falta memoria de GPU:** cambiar `batch=16` por `batch=8`.
- **Sin computadora con GPU:** usar Google Colab. Subir la carpeta (o el zip y descomprimirlo con `!unzip`), elegir *Entorno de ejecución → Cambiar tipo → GPU*, ejecutar `!pip install ultralytics` y abrir el notebook con la carpeta como directorio de trabajo (`%cd monedas_trabajo_final`).
- **Usar el YOLO parcial de 5 épocas en vez de entrenar** (solo como respaldo): copiar `progreso/yolo_cpu_5_epocas/best_epoca5.pt` como `pesos/yolo11n_monedas_best.pt`. No es el modelo final: si se usa, hay que decirlo en el notebook y en el informe.

---

## 3. Qué se decidió y por qué

- **Problema:** dada una foto cenital de monedas brasileñas (5, 10, 25, 50 centavos y 1 real) sobre fondo claro, devolver cada moneda con su valor y el **monto total**. La tarea principal es el **conteo**; la detección es un paso intermedio.
- **Datos:** *Brazilian Coins* v2 (Kaggle `lgmoneda/br-coins` / IEEE DataPort, DOI 10.21227/kj4c-y809, CC BY-NC-SA 4.0). Son 6.021 fotos de 640×480 y 21.799 monedas anotadas como círculos. El valor total va en el nombre del archivo y coincide con la suma de las etiquetas en el 100 % de las fotos. Hay 120 polígonos `finger` (dedos) que no son monedas.
- **Hallazgo clave:** las fotos se tomaron en **ráfagas cada 6 s** con las mismas monedas: el 95 % de los pares consecutivos tienen las mismas monedas y 161 son casi idénticos. Una partición aleatoria filtraría fotos gemelas a prueba.
- **Particiones:** 26 bloques de captura separados por pausas de más de 15 min, cada uno entero en una sola partición.
  - **Fotos con varias monedas:** partición temporal. Entrenamiento con octubre, validación con el 17-nov de madrugada y prueba con el 17-nov de noche.
  - **Fotos con una moneda:** bloques elegidos para cubrir las 5 clases en prueba.
  - **Resultado:** 4.351 fotos de entrenamiento, 753 de validación y 917 de prueba.
  - **Verificación:** 0 gemelas entre particiones, frente a 41 (prueba) y 28 (validación) con una partición aleatoria.
- **Método clásico:**
  1. Normalizar por el fondo, estimado con un cierre morfológico (corrige la iluminación y el balance de blancos).
  2. Umbral y morfología para la máscara de monedas.
  3. Transformada de Hough para encontrar los círculos (se descartan los que no caen en la máscara).
  4. 14 características por moneda (radio + color Lab/HSV del centro y del anillo) y un SVM RBF calibrado (Platt). Incluye una clase "no es moneda".
  5. El monto es la suma de los valores.

  Se probó watershed sobre la transformada de distancia como alternativa: F1 de detección 0,948 frente a 0,995 de Hough en validación.
- **Método profundo:** YOLO11n preentrenado en COCO + *fine-tuning*, 640 px, AdamW, 20 épocas como máximo con paciencia 6, semilla 0.
  - *Augmentation* solo en entrenamiento: mosaico, volteos, HSV, escala ±20 % y traslación.
  - El umbral de confianza se elige en validación, igual que el del clásico.
- **Evaluación:** las mismas funciones de métrica para ambos.
  - **Métricas:** MAE del monto (R$), % de fotos con monto exacto, conteo, *precision*/*recall*/F1 con IoU ≥ 0,5, mAP@0,5 y mAP@0,5:0,95.
  - **Condiciones:**
    - **C1** referencia (fotos de prueba con monedas separadas);
    - **C2** monedas en contacto;
    - **C3** iluminación alterada (exposición, dominante de color y gradiente);
    - **C4** ruido y desenfoque;
    - **control** de una sola moneda.

    C3 y C4 usan las mismas fotos de C1, con semilla fija por foto.
  - **Además:** intervalos de confianza por *bootstrap* pareado, tiempos en la misma CPU (y en GPU si hay), recursos, y una curva de cantidad de datos (5–100 % para el clásico; 10 % y 100 % para YOLO).
- **Explicabilidad:** espacio de características e importancia por permutación (clásico), Grad-CAM por detección (YOLO) y ejemplos de aciertos y errores lado a lado.

---

## 4. Resultados obtenidos hasta ahora

### Método clásico: resultados FINALES (no dependen de YOLO; se reproducirán idénticos)
Parámetros elegidos en validación: Hough con umbral de máscara 0,85 y `param2` = 30; SVM con C = 10, gamma = `scale` y umbral τ = 0,8. Exactitud del SVM en validación: 0,986.

| Condición | Fotos | MAE monto (R$) | Monto exacto | F1 | mAP@0,5 |
|---|---|---|---|---|---|
| C1 Referencia | 365 | 0,013 | 95,1 % | 0,993 | 0,991 |
| C2 Contacto | 126 | 0,037 | 88,1 % | 0,991 | 0,987 |
| C3 Iluminación | 365 | 0,015 | 92,3 % | 0,989 | 0,991 |
| C4 Ruido y desenfoque | 365 | 0,025 | 78,1 % | 0,965 | 0,976 |
| Control: una moneda | 426 | 0,022 | 93,2 % | 0,933 | 0,918 |

Tiempo en CPU (1 hilo): ~31 ms por foto. Entrenamiento: ~1,5 min (extracción de características + SVM).

### YOLO: resultados PRELIMINARES (modelo a medio entrenar; no usar en el informe final)
Con el modelo de la época 4 (CPU), en la prueba completa: C1 90,1 % de montos exactos, C2 92,9 %, C3 55,1 % y C4 25,5 %. Indica que YOLO podría ser más frágil ante iluminación y ruido que el clásico, pero **hay que confirmarlo con el modelo de 20 épocas**. Su *augmentation* de color podría cambiar el resultado en C3.

Validación por época del entrenamiento en CPU (mAP@0,5 / mAP@0,5:0,95): 1 → 0,984 / 0,908 · 2 → 0,990 / 0,903 · 3 → 0,988 / 0,916 · 4 → 0,992 / 0,920 · 5 → 0,992 / 0,927.

---

## 5. Mapa de archivos

| Ruta | Qué es |
|---|---|
| `monedas_clasico_vs_profundo.ipynb` | **El entregable.** Notebook final, ejecutado de principio a fin con todas sus salidas |
| `requirements.txt` | Dependencias (versiones mínimas + versiones exactas usadas) |
| `particiones.csv` | Partición usada (el notebook la regenera igual) |
| `pesos/yolo11n.pt` | Pesos preentrenados en COCO desde los que parte el *fine-tuning* |
| `informe_proceso.md` | Copia local del informe del proceso (las secciones pendientes están marcadas) |
| `progreso/yolo_cpu_5_epocas/` | Entrenamiento interrumpido en CPU: métricas por época, configuración, lotes con *augmentation* y modelo de la época 5 |
| `progreso/prueba_completa_con_yolo_parcial.ipynb` | El notebook ejecutado de punta a punta con el YOLO parcial. Sirve para ver todas las salidas y figuras ya funcionando |
| `progreso/figuras_prueba/` | Figuras de esa prueba |
| `desarrollo/` | Código fuente del notebook (`nb_a.py`…`nb_d.py` + `build_nb.py`, que lo regenera) y los scripts de desarrollo |
| `documentos/` | Enunciado (PDF), propuesta del proyecto e ideas anteriores (gesto de asistencia) |

---

## 6. El informe del proceso
- Versión en línea (editable y exportable a Word o PDF): https://claude.ai/artifact/UActzsujjis1xjtQFBTa9k
- Copia local: `informe_proceso.md`

## 7. Para continuar con Claude en la otra computadora
Abrir Claude Code en esta carpeta y escribir algo como:

> Estoy continuando el trabajo final de monedas (clásico vs YOLO). Lee `LEEME_PRIMERO.md` e `informe_proceso.md`. Ejecuta el notebook en la GPU, revisa los resultados, completa las celdas [COMPLETAR TRAS EJECUTAR] con las cifras reales y termina las secciones pendientes del informe.

## 8. Historia del proyecto (contexto de la conversación)
1. La primera idea fue el **punto 15** (reconocimiento de acciones): un gesto de asistencia con los brazos en "Y". Se hizo una propuesta y un mini-ppt (`documentos/`). Se descartó porque exigía capturar ~900 fotos de 15 personas.
2. Se exploraron muchas alternativas con datos accesibles y se eligió **contar el monto en monedas**, con un dataset público y anotado.
3. Se escribió la propuesta formal (`documentos/propuesta-monedas.md`) y luego el notebook completo y este paquete.
