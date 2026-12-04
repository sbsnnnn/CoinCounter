# Informe del proceso — ¿Cuánto dinero hay en la foto?

29-nov-2026 · Esta copia local es la versión completa. La versión en línea (https://claude.ai/artifact/UActzsujjis1xjtQFBTa9k) quedó como estaba el 28-nov, con 7 de 12 secciones: desde la computadora con GPU no se pudo acceder a ella para actualizarla.

> **Estado:** 12 de 12 secciones escritas. Todas las cifras salen de la ejecución completa del notebook en una laptop con GPU NVIDIA RTX 3050 (28 y 29-nov-2026).

## Resumen

Se construyó un notebook que calcula cuánto dinero hay en una foto de monedas brasileñas con dos métodos, evaluados sobre las mismas fotos de prueba y con las mismas funciones de métrica:

- **Clásico:** normalización por el fondo, máscara por umbral y morfología, círculos de Hough y un SVM con 14 características de color y tamaño.
- **Profundo:** YOLO11n preentrenado en COCO, con *fine-tuning*.

Los datos (*Brazilian Coins* v2, 6.021 fotos) se repartieron por bloques de captura, así que ninguna foto de prueba tiene una gemela en entrenamiento.

| Condición (prueba) | Clásico | YOLO | YOLO − clásico (IC95 %) |
| --- | --- | --- | --- |
| C1 Referencia (monedas separadas) | 95,1 % | 100 % | +4,9 puntos (+2,7 a +7,1) |
| C2 Monedas en contacto | 88,1 % | 99,2 % | +11,1 (+5,6 a +17,5) |
| C3 Iluminación alterada | 92,3 % | 84,1 % | −8,2 (−12,9 a −3,3) |
| C4 Ruido y desenfoque | 78,1 % | 15,3 % | −62,7 (−68,8 a −56,4) |
| Control: una moneda | 93,2 % | 98,6 % | +5,4 (+3,1 a +7,8) |

*Porcentaje de fotos con el monto exacto. Intervalos de confianza por* bootstrap *pareado.*

**Conclusión.** YOLO es mejor cuando las fotos se parecen a las de entrenamiento, incluso con monedas en contacto. Además, con solo 435 fotos ya supera al clásico entrenado con 4.351. El clásico es mucho más robusto a los cambios de imagen: con otra iluminación pierde 2,7 puntos (YOLO, 15,9) y con ruido y desenfoque, 17,0 (YOLO, 84,7). También es más rápido en CPU (25 frente a 31 ms por foto con un hilo) y se entrena en 1,6 min sin GPU. Para una caja con cámara fija y luz controlada conviene YOLO. Con luz o cámara variables, el clásico es más seguro, aunque ninguno de los dos alcanza para exigir el monto exacto en esas condiciones.

## Punto de partida: qué pedía el trabajo

El enunciado pide resolver un mismo problema de visión con un enfoque clásico y uno profundo, compararlos con evidencia en al menos tres condiciones y entregar un notebook ejecutable más una exposición (20 puntos). La rúbrica no premia que gane el modelo profundo: premia la validez de la comparación, el análisis y la defensa de las conclusiones. Cada requisito se tradujo en una decisión concreta:

| Requisito del enunciado | Decisión tomada |
| --- | --- |
| Problema de la lista, con alcance acotado | Alternativa 14 (conteo de piezas pequeñas): calcular el monto de un grupo de monedas |
| Una tarea principal | Conteo del monto total; la detección de cada moneda es un paso intermedio |
| Procedencia, cantidad, categorías y anotaciones | Dataset público *Brazilian Coins* v2: 6.021 fotos, 21.799 monedas anotadas, 5 denominaciones |
| Particiones sin duplicados, separadas por sesión | Bloques de captura separados por pausas de más de 15 min; partición temporal para las fotos con varias monedas |
| *Data augmentation* solo en entrenamiento | Solo en el *dataloader* de entrenamiento de YOLO; el clásico no usa aumento |
| Clásico con técnicas vistas en clase | Normalización por fondo (morfología), umbral, transformada de Hough (y watershed como alternativa), características de color y tamaño + SVM |
| Profundo con un enfoque visto en clase | YOLO11n preentrenado en COCO + *fine-tuning* |
| Misma tarea, mismo conjunto de prueba, métricas pertinentes | Las mismas funciones de evaluación para ambos: monto (MAE, % exacto), conteo y detección (P, R, F1, mAP con IoU 0,5) |
| Al menos tres condiciones | Referencia, monedas en contacto, iluminación alterada, ruido y desenfoque, más un control de una moneda |
| Tiempo, recursos, datos y esfuerzo | Ambos métodos cronometrados en la misma CPU (YOLO además en GPU); curva de aprendizaje del 5 % al 100 % de los datos |
| Explicabilidad | Grad-CAM por detección, espacio de características e importancia por permutación, aciertos y errores |
| Reproducibilidad | `requirements.txt`, descarga automática de datos, pesos guardados y opción de evaluar sin reentrenar |

## Datos: obtención y exploración

Se usó la versión 2 del dataset *Brazilian Coins* (Kaggle `lgmoneda/br-coins`, con las anotaciones del *Brazilian Coin Detection Dataset* de IEEE DataPort, DOI 10.21227/kj4c-y809). Se descargó sin cuenta desde la URL pública de Kaggle (~1,09 GB, licencia CC BY-NC-SA 4.0). Solo se extrajo la carpeta `COCO_labelme_regression`: 6.021 fotos de 640×480 px, cada una con su JSON de *labelme*.

**Cómo vienen las anotaciones.** Cada moneda es un círculo (centro + un punto del borde) o, si está cortada por el borde, un polígono. El valor total de la foto va en el nombre del archivo (`90_1477854720.jpg` = 90 centavos), seguido del instante de captura.

| Denominación | Monedas anotadas | Radio medio (px) | Diámetro real (mm) |
| --- | --- | --- | --- |
| 5 centavos | 8.233 | 35,2 ± 1,0 | 22 |
| 10 centavos | 7.844 | 32,1 ± 1,0 | 20 |
| 25 centavos | 3.007 | 39,9 ± 1,3 | 25 |
| 50 centavos | 1.771 | 36,5 ± 1,4 | 23 |
| 1 real | 944 | 42,2 ± 1,8 | 27 |

**Hallazgos de la exploración que cambiaron el diseño:**

- **Control de calidad:** en las 6.021 fotos, la suma de las etiquetas coincide con el valor del nombre del archivo. El monto real de cada foto es confiable.
- **Etiqueta inesperada `finger`:** el primer script de lectura falló al intentar convertir `finger` en número. Hay 120 polígonos de dedos en 53 fotos; se excluyeron como monedas y se usan como ejemplo de distractor.
- **El tamaño no basta:** a distancia fija el radio es muy estable, pero 5c y 50c difieren en ~1 px y 25c y 1R en ~2 px. El color tiene que hacer el resto.
- **Desbalance:** hay ~9 veces más monedas de 5c que de 1 real.
- **Captura en ráfagas:** la mediana entre fotos consecutivas es de 6 s, con las mismas monedas movidas entre disparos. Este hallazgo definió cómo particionar (sección siguiente).
- **Casos difíciles naturales:** 847 fotos con monedas en contacto, 53 con dedos y 9 con monedas cortadas por el borde.

## Particiones y control de fuga

Con la partición por bloques ninguna foto de prueba tiene una gemela en entrenamiento; con una partición aleatoria del mismo tamaño habría 41. Ese contraste es la evidencia principal de que la comparación no está inflada.

**Por qué no se repartió al azar.** El nombre de cada archivo incluye el instante de captura. Reconstruyendo la línea de tiempo apareció que la mediana entre fotos consecutivas es de **6 s**. De 2.964 pares consecutivos de fotos con varias monedas, **2.805 (95 %) tienen exactamente las mismas monedas** y **161 son prácticamente idénticos** (todas las monedas a menos de 5 px de su posición anterior).

**Regla usada.**

1. Las fotos se agrupan en **26 bloques de captura**, separados por pausas de más de 15 min. Cada bloque va entero a una sola partición.
2. **Fotos con varias monedas (la tarea principal):** partición temporal. Los últimos bloques (17-nov, noche) van a prueba, los anteriores (17-nov, madrugada) a validación y todo octubre a entrenamiento. Así también se mide si el sistema funciona en una sesión de captura posterior.
3. **Fotos con una moneda:** el autor las tomó por denominación, así que se eligieron los bloques 1 y 3 para prueba (cubren las 5 clases) y los bloques 0, 2, 4 y 6 para validación.
4. Validación se usa para elegir parámetros, umbrales y la época de YOLO. Prueba se usa solo en la evaluación final.

| Partición | Fotos con 1 moneda | Fotos con varias | Total | % | Fotos con contacto | Monedas de 1 real |
| --- | --- | --- | --- | --- | --- | --- |
| Entrenamiento | 2.301 | 2.050 | 4.351 | 72,3 | 577 | 609 |
| Validación | 329 | 424 | 753 | 12,5 | 144 | 108 |
| Prueba | 426 | 491 | 917 | 15,2 | 126 | 227 |

**Verificación.** Se buscó, para cada foto de validación y prueba, alguna foto de entrenamiento con las mismas monedas en la misma posición (todas a menos de 5 px). Con la partición usada hay **0** en prueba y **0** en validación; con una aleatoria habría **41** y **28**. La foto de prueba más cercana en el tiempo a una de entrenamiento está a **8,35 h**. El *data augmentation* solo se aplica al entrenamiento de YOLO.

## Método clásico: diseño y ajuste

El método clásico encuentra el 99,5 % de las monedas en validación y acierta el monto exacto en el 95,1 % de las fotos de referencia de prueba. Estos resultados son finales: no dependen de YOLO.

**Diseño (cuatro pasos):**

1. **Normalizar por el fondo:** el papel se estima con un cierre morfológico en baja resolución, que borra las monedas. Al dividir la imagen por ese fondo se corrigen la iluminación no uniforme y el balance de blancos.
2. **Máscara de monedas:** píxeles más oscuros que el papel, con apertura, cierre y relleno de brillos.
3. **Detectar círculos con Hough:** se descartan los círculos cuyo interior no cae en la máscara.
4. **Clasificar cada moneda con un SVM:** 14 características (radio + color Lab/HSV del centro y del anillo). Hay una clase extra “no es moneda” para las falsas detecciones. El monto es la suma.

**Cómo se eligieron los parámetros.**

- **Detector:** malla de 24 combinaciones de Hough y 8 de watershed sobre 300 fotos de validación, con el F1 de detección como criterio. Hough ganó con F1 0,995 frente a 0,948 de watershed. Los valores elegidos (umbral 0,85, `param2` = 30) están en una meseta: el método no es frágil ante ellos.
- **SVM:** se entrenó con las 14.265 detecciones reales de las fotos de entrenamiento, etiquetadas por su coincidencia con las anotaciones. Luego se buscó C, gamma y el umbral τ en validación, minimizando el error del monto. Se eligió C = 10, gamma = `scale` y τ = 0,8, con exactitud de 0,986 sobre las detecciones de validación.

| Condición (prueba) | Fotos | Error medio del monto (R$) | Monto exacto | F1 |
| --- | --- | --- | --- | --- |
| C1 Referencia | 365 | 0,013 | 95,1 % | 0,993 |
| C2 Monedas en contacto | 126 | 0,037 | 88,1 % | 0,991 |
| C3 Iluminación alterada | 365 | 0,015 | 92,3 % | 0,989 |
| C4 Ruido y desenfoque | 365 | 0,025 | 78,1 % | 0,965 |
| Control: una moneda | 426 | 0,022 | 93,2 % | 0,933 |

La iluminación alterada casi no lo afecta, probablemente porque normaliza por el fondo. Lo que más lo daña es el ruido con desenfoque. Aun así sigue contando bien las monedas (conteo exacto en el 97,5 % de las fotos): falla al clasificarlas, porque el color medido cambia y confunde sobre todo 10c con 5c. En la laptop final procesa una foto en 25 ms con un solo hilo de CPU y se entrena en 1,6 min. En la laptop sin GPU eran ~31 ms y ~1,5 min.

## Método profundo: YOLO11n con *fine-tuning*

YOLO detecta y clasifica cada moneda en una sola pasada. El monto es la suma de las detecciones con confianza ≥ τ.

**Por qué este modelo.**

- **Un detector y no un clasificador:** las fotos tienen de 1 a 14 monedas, así que hay que encontrar cada una antes de clasificarla.
- **La variante más chica (*nano*, 2,6 M de parámetros, 5,5 MB):** se podía entrenar incluso en la laptop sin GPU. Las monedas son objetos grandes y simples (≈70–90 px de diámetro).
- ***Fine-tuning* desde COCO:** se ajustan todas las capas a partir de pesos preentrenados. Con ~4.300 fotos, entrenar desde cero sería más lento y más propenso al sobreajuste.

**Configuración.**

| Aspecto | Valor |
| --- | --- |
| Entrada | 640 px por el lado mayor (resolución nativa); cajas derivadas de los círculos o polígonos anotados |
| Optimización | AdamW automático (lr 0,001111), lote de 16, 20 épocas como máximo, parada temprana con paciencia 6; se guarda la mejor época en validación |
| *Augmentation* (solo entrenamiento) | Mosaico (se apaga en las últimas 5 épocas); volteos horizontal y vertical (la foto es cenital); HSV con tono ±1,5 %, saturación ±70 % y brillo ±40 %; traslación ±10 %; escala limitada a ±20 %, porque el tamaño aparente ayuda a separar 10c de 25c |
| Reproducibilidad | Semilla 0, modo determinista, precisión mixta (AMP) |
| Procesos de carga de datos | `workers=0` (ver el problema 11) |

**Entrenamiento en GPU (NVIDIA RTX 3050 Laptop, 4 GB).**

- **100 % de los datos (4.351 fotos):** 20 épocas en **27,5 min**, unos 83 s por época. En la laptop sin GPU cada época tardaba ~8 min, así que es unas 6 veces más rápido. Ese primer intento en CPU llegó a 5 épocas y se descartó.
- **Curvas:** el mAP@0,5 de validación queda entre 0,986 y 0,993 desde la segunda época. El mAP@0,5:0,95 sube de 0,908 a su mejor valor, 0,939, en la época 20. La parada temprana no se activó, y no hay señales de sobreajuste: las pérdidas de validación no suben.
- **10 % de los datos (435 fotos):** 4,8 min. Su mejor mAP@0,5:0,95 en validación fue 0,933, en la época 17.
- **Uso de la GPU:** durante el entrenamiento la GPU estuvo ocupada ~30 % del tiempo en promedio (con picos de 86 %) y el proceso usaba ~5 núcleos de CPU. Con `workers=0`, la lectura y el *augmentation* de las fotos ocurren en el proceso principal, y la GPU espera entre lotes. Con 4 procesos de carga (la corrida que agotó la memoria) la primera época había tardado 84 s, prácticamente lo mismo. En este equipo, el límite son la CPU y la memoria del sistema, no la GPU.

**Umbral de confianza.** Se eligió τ = 0,7 en validación: error medio del monto R$ 0,002 y 96,4 % de fotos exactas. Entre 0,5 y 0,7 el resultado casi no cambia.

**Registros.** Las métricas por época están en `runs/*/results.csv`. El registro completo del entrenamiento, tal como lo imprimió el notebook, está en `runs/registro_entrenamiento_notebook.txt`.

## Evaluación

**Protocolo.** Ambos métodos procesan las mismas fotos de prueba, cada uno con su umbral elegido en validación, y se evalúan con las mismas funciones:

- **Monto:** error medio absoluto en R$ y % de fotos con el monto exacto.
- **Conteo:** error medio absoluto, % de fotos con el conteo exacto, sobreconteo y subconteo.
- **Detección:** precisión, recall y F1 con IoU ≥ 0,5; AP por denominación; mAP@0,5 y mAP@0,5:0,95, con interpolación COCO de 101 puntos.

**Condiciones.**

| Condición | Fotos | Monedas | Cómo se obtiene |
| --- | --- | --- | --- |
| C1 Referencia | 365 | 2.543 | Fotos de prueba con varias monedas separadas, originales |
| C2 Monedas en contacto | 126 | 1.375 | Fotos de prueba donde al menos dos monedas se tocan, originales |
| C3 Iluminación alterada | 365 | 2.543 | Las fotos de C1 con otra lámpara simulada: ganancia ×0,55–0,75 o ×1,25–1,45, dominante cálida o fría de 10–25 % y gradiente lateral de 25–45 % |
| C4 Ruido y desenfoque | 365 | 2.543 | Las fotos de C1 con desenfoque gaussiano (σ de 1 a 2 px) y ruido gaussiano (σ de 8 a 16 niveles) |
| Control: una moneda | 426 | 426 | Fotos de prueba con una sola moneda |

C3 y C4 son pareadas con C1: cambia solo la condición. Cada alteración usa una semilla fija por foto, así que es reproducible.

**Resultados en prueba.**

| Condición | Método | Error medio del monto (R$) | Monto exacto | Conteo exacto | Subconteo / sobreconteo | F1 | mAP@0,5:0,95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | Clásico | 0,013 | 95,1 % | 98,9 % | 0,8 % / 0,3 % | 0,993 | 0,755 |
| C1 | YOLO | 0,000 | 100 % | 100 % | 0 / 0 | 1,000 | 0,944 |
| C2 | Clásico | 0,037 | 88,1 % | 96,0 % | 3,2 % / 0,8 % | 0,991 | 0,790 |
| C2 | YOLO | 0,0004 | 99,2 % | 100 % | 0 / 0 | 0,999 | 0,941 |
| C3 | Clásico | 0,015 | 92,3 % | 97,5 % | 2,5 % / 0 | 0,989 | 0,755 |
| C3 | YOLO | 0,062 | 84,1 % | 92,6 % | 5,5 % / 1,9 % | 0,980 | 0,935 |
| C4 | Clásico | 0,025 | 78,1 % | 97,5 % | 2,5 % / 0 | 0,965 | 0,790 |
| C4 | YOLO | 0,218 | 15,3 % | 63,0 % | 18,9 % / 18,1 % | 0,713 | 0,734 |
| Control | Clásico | 0,022 | 93,2 % | 98,6 % | 0,7 % / 0,7 % | 0,933 | 0,672 |
| Control | YOLO | 0,002 | 98,6 % | 99,8 % | 0 / 0,2 % | 0,987 | 0,889 |

**Lectura.**

- **YOLO gana en C1, C2 y el control.** En C2 es donde más se nota: el clásico pierde monedas que se tocan (subconteo en el 3,2 % de las fotos) y YOLO no.
- **El clásico gana en C3 y C4.** En C4, YOLO clasifica como 10c 492 de las 527 monedas de 5c (AP de 5c = 0,316) y aparecen detecciones falsas sobre el fondo. En C3 lee la 50c plateada como 10c (23 casos) o no la detecta (18).
- **El clásico cuenta bien incluso en C4** (97,5 % de conteos exactos): sus errores son de clasificación, sobre todo 10c leída como 5c.
- **El mAP@0,5:0,95 del clásico es bajo** (0,755 en C1), porque la caja que sale del círculo de Hough es menos ajustada. Para el monto alcanza con IoU ≥ 0,5.
- **Las diferencias son reales:** en las cinco condiciones, el intervalo de confianza al 95 % del *bootstrap* pareado (tabla del resumen) no contiene el 0.

**Tiempo y recursos.** Se midió en la misma laptop: Intel Core i5-11400H (12 hilos lógicos), 7,8 GB de RAM y NVIDIA RTX 3050 Laptop. Los tiempos son medianas por foto.

| | Clásico (Hough + SVM) | YOLO11n |
| --- | --- | --- |
| CPU, 1 hilo | 25 ms | 31 ms |
| CPU, 6 hilos | — | 30 ms |
| GPU | — | 8,9 ms |
| Parámetros | 1.048 vectores de soporte × 14 características | 2,61 M de pesos |
| Tamaño en disco | 0,21 MB | 5,5 MB |
| Entrenamiento | 1,6 min en CPU | 27,5 min en GPU (~2,7 h en la CPU de la laptop original) |
| Anotación necesaria | Denominación de cada moneda (los círculos anotados se usan para etiquetar las detecciones) | Caja y denominación de cada moneda |
| Hiperparámetros ajustados | 5 (umbral, `param2`, C, gamma, τ) | Épocas (parada temprana) y τ |

**Cantidad de datos.** Se evaluó en las 491 fotos de prueba originales con varias monedas (C1 + C2):

| Fotos de entrenamiento | 218 (5 %) | 435 (10 %) | 1.088 (25 %) | 2.176 (50 %) | 4.351 (100 %) |
| --- | --- | --- | --- | --- | --- |
| Clásico: monto exacto | 87,4 % | 85,3 % | 79,8 % | 90,2 % | 93,3 % |
| YOLO: monto exacto | — | 95,9 % | — | — | 99,8 % |

- **YOLO no necesita más datos que el clásico:** con el 10 % ya lo supera entrenado con todo.
- **La curva del clásico no es monótona:** hay una sola muestra por tamaño y el detector de Hough no aprende de los datos. Las diferencias por debajo del 50 % no son concluyentes.

## Explicabilidad

- **Espacio de características del clásico:**
  - **Tamaño frente a amarillo (b\*):** la 10c es la más chica; 25c y 1R, las más grandes. El amarillo del centro separa las doradas (5c, 10c, 25c) de la 50c y del centro plateado de la 1R.
  - **Tono rojizo (a\*):** separa la 5c, que es cobriza.
  - **Contraste anillo/centro:** identifica la 1R bimetálica.
  - **Importancia por permutación:** confirma que el SVM decide sobre todo con el radio y con el tono rojo–verde (a\*) del anillo y del centro. Son pistas con significado físico, no artefactos.
- **Grad-CAM de YOLO:**
  - **Aciertos:** el mapa suele activarse en el centro con relieve de la moneda (5c, 25c, 1R), pero a veces las zonas más activas están en monedas vecinas (10c y 50c). Cada celda de los niveles P4 y P5 ve una región mayor que una moneda, así que el modelo usa el contexto.
  - **Único error en C2 (predijo 10c, era 5c):** la activación está en la moneda que la toca, no en la detectada.
  - **Error en C3 (predijo 25c, era 50c):** mira el centro de la moneda, pero con la luz alterada la plateada parece dorada.
  - **Limitación:** Grad-CAM sobre un detector es una aproximación y estos mapas se leen como indicios, no como prueba.
- **Aciertos y errores lado a lado (figura `07_aciertos_errores`):** cada método falla en fotos distintas. Además, un monto correcto puede esconder dos errores que se compensan: en un ejemplo de C4, YOLO pierde una 5c y lee otra 5c como 10c, y el total da justo. Por eso se informan también el conteo y el F1.
- **Sesgos y situaciones de fallo** (sección 7.3 del notebook):
  - Todo el dataset usa las mismas monedas físicas, el mismo fondo, la misma cámara y la misma distancia.
  - Hay pocas monedas de 1 real y casi ninguna apilada.
  - C3 y C4 son simuladas.
  - Cada YOLO se entrenó una sola vez y la curva de datos usa una sola muestra por tamaño.

  Con otro fondo, otra distancia u otra cámara, el clásico perdería su referencia de tamaño y de color y YOLO quedaría fuera de su distribución de entrenamiento. Ninguna de las dos situaciones se midió.

## Problemas encontrados y cómo se resolvieron

Ninguno de estos problemas quedó abierto. Los más importantes para la validez del trabajo son el 4 y el 6.

| # | Problema | Consecuencia | Solución |
| --- | --- | --- | --- |
| 1 | El equipo no tenía paquetes de Python (Python 3.14) ni GPU NVIDIA, solo gráfica integrada AMD | No se podía entrenar con CUDA | Entorno virtual con PyTorch CPU; YOLO empezó a entrenarse en CPU (~8 min por época) y luego se pasó a una laptop con GPU NVIDIA RTX 3050 (4 GB) |
| 2 | IEEE DataPort exige iniciar sesión | No se podía descargar desde la fuente oficial | Se usó la descarga pública de Kaggle, que incluye la misma versión 2 con anotaciones |
| 3 | Etiqueta `finger` en las anotaciones | El primer script falló al leer el valor de la moneda | Los dedos se separan de las monedas y se cuentan como distractor |
| 4 | Fotos en ráfagas cada 6 s, con las mismas monedas | Una partición aleatoria filtraría fotos casi idénticas a prueba | Partición por bloques de captura y verificación explícita de gemelas entre particiones |
| 5 | Los bloques de una moneda se fotografiaron por denominación | Un bloque al azar podía dejar una clase fuera de prueba | Se eligieron los bloques de prueba para cubrir las 5 denominaciones |
| 6 | `cv2.watershed` no inunda sobre el relieve de distancia: usa diferencias de color entre vecinos | Regiones absurdas (un círculo gigante sobre varias monedas); F1 de detección ~0,78 | Se cambió a `skimage.segmentation.watershed` sobre −distancia (F1 ~0,95). Aun así, Hough fue mejor |
| 7 | El óptimo de Hough cayó en el borde de la primera malla de parámetros | No se sabía si había un valor mejor fuera de ella | Se amplió la malla: el F1 forma una meseta y se fijó un criterio de desempate |
| 8 | scikit-learn 1.9 marcó como obsoleto `SVC(probability=True)` | Avisos y riesgo de que el código deje de funcionar | Se usó `CalibratedClassifierCV` (calibración de Platt) |
| 9 | El parámetro `fraction` de Ultralytics toma las primeras fotos en orden alfabético, es decir, ordenadas por monto | El 10 % no habría sido aleatorio | Se generó una lista propia con una muestra aleatoria del 10 %, la misma para ambos métodos |
| 10 | Cargar las 6.021 fotos en memoria ocuparía ~5,5 GB | El notebook podría quedarse sin RAM | Las fotos se leen bajo demanda, una a la vez |
| 11 | En la laptop con GPU (Windows, 7,8 GB de RAM), el primer entrenamiento se cortó al empezar la época 2 con `CUDA out of memory`, aunque la GPU tenía 2 GB libres | Se perdió la primera corrida (~7 min) | El registro de Windows mostró que se había agotado la **memoria virtual del sistema** (31,7 de 31,8 GB): en Windows cada proceso del *dataloader* carga su propia copia de CUDA (~1,5 GB) y Ultralytics usa 4 procesos para entrenar y 8 para validar. Se fijó `workers=0`: cada época tardó ~83 s, prácticamente lo mismo que con 4 procesos (84 s), y la memoria quedó estable en ~17 GB |
| 12 | La conexión a internet se cortó varias veces mientras se descargaban PyTorch con CUDA (2,1 GB) y el dataset | pip abandonó la descarga de PyTorch al 86 % después de 6 reintentos | Ambos archivos se bajaron con `curl` en 8 partes que se reanudan solas; se verificó el SHA-256 publicado de PyTorch y el CRC del zip antes de usarlos |
| 13 | Al revisar las figuras de la ejecución final, los títulos de `07_aciertos_errores` decían "R1.35—realR 1.20" y las etiquetas del eje x de `06_curva_datos` se encimaban | Dos figuras ilegibles en parte | Matplotlib interpreta el texto entre dos `$` como fórmula: se escribió `R\$`. En el eje se marcaron solo los tamaños probados. El notebook se volvió a ejecutar cargando los pesos (7,8 min): métricas idénticas, y el registro del entrenamiento se guardó en `runs/registro_entrenamiento_notebook.txt` |

## Cumplimiento de la rúbrica

El notebook cubre los 12 puntos de entrega y resultados (notebook 5 + resultados 7). Los 8 puntos de la exposición dependen de cómo la presente el grupo; la última sección de este informe da un guion y las preguntas probables.

| Criterio (puntos) | Dónde se cumple en el notebook | Evidencia concreta |
| --- | --- | --- |
| Organización y documentación (2) | Portada con mapa de la rúbrica; secciones 1 a 8 en el orden pedido | Cada decisión explicada en Markdown junto a su código; referencias al final |
| Ejecución y reproducibilidad (3) | Instrucciones, `requirements.txt`, celda de descarga, `ENTRENAR_YOLO` | Pesos y registros guardados; partición en `particiones.csv`; semillas fijas |
| Validez de la comparación (3) | Sección 3 (particiones) y 3.4 (métricas comunes) | Mismo conjunto de prueba y mismas funciones de métrica; sin fuga comprobada; umbrales elegidos en validación |
| Condiciones y costo (2) | Sección 6 | 4 condiciones + control; tiempos de ambos en la misma CPU (y YOLO en GPU); recursos; curva de cantidad de datos |
| Análisis crítico y explicabilidad (2) | Sección 7 | Grad-CAM por detección; espacio de características e importancia por permutación; aciertos y errores; sesgos y situaciones de fallo |
| Dominio técnico (3) | Exposición | Este informe explica cada decisión y sus alternativas |
| Claridad y demostración (3) | Exposición + función `demo()` del notebook | Figuras listas en `figuras/`; demo lado a lado con monto y tiempo |
| Defensa de conclusiones (2) | Sección 6 (las 4 preguntas) y 8 | Intervalos de confianza por *bootstrap* para cada diferencia |

## Archivos entregados y cómo reproducir

La carpeta `entrega/` reúne todo lo que se entrega: el notebook ejecutado, `requirements.txt`, `particiones.csv`, `resultados_por_condicion.csv`, este informe y las carpetas `pesos/`, `runs/` y `figuras/`. Los datos (~1,5 GB) no se entregan: el notebook los descarga solo.

| Archivo o carpeta | Qué contiene |
| --- | --- |
| `monedas_clasico_vs_profundo.ipynb` | Notebook final; se entrega ejecutado de principio a fin, con todas las salidas |
| `requirements.txt` | Dependencias (versiones mínimas + versiones exactas usadas) |
| `particiones.csv` | Partición usada: cada foto con su bloque de captura y su partición |
| `resultados_por_condicion.csv` | Tabla final de métricas por método y condición (la genera el notebook) |
| `pesos/yolo11n_monedas_best.pt` | YOLO entrenado con el 100 % del entrenamiento (lo genera el notebook) |
| `pesos/yolo11n_monedas_10pct_best.pt` | YOLO entrenado con el 10 % (experimento de cantidad de datos) |
| `pesos/clasico_svm.joblib` | Clasificador SVM del método clásico, con sus parámetros y umbral |
| `pesos/yolo11n.pt` | Pesos preentrenados en COCO desde los que se partió |
| `runs/` | Registros de entrenamiento de YOLO: métricas por época, configuración, tiempo, curvas y lotes con *augmentation*. `registro_entrenamiento_notebook.txt` guarda la salida del entrenamiento tal como la imprimió el notebook |
| `figuras/` | Figuras principales del notebook en PNG, listas para la exposición |

**Para reproducir:**

1. Crear el entorno: `python -m venv .venv`, instalar PyTorch (con CUDA si hay GPU) y luego `pip install -r requirements.txt`.
2. Abrir el notebook y ejecutar todas las celdas. En modo automático (`ENTRENAR_YOLO = None`) entrena YOLO solo si faltan los pesos; si están, los carga y reproduce la evaluación.
3. Para forzar el reentrenamiento, poner `ENTRENAR_YOLO = True`.

## Preparación para la exposición

El enunciado no fija la duración. El guion está pensado para ~15 min y 4 integrantes; se ajusta al tiempo que indique el docente. La rúbrica exige que **todos** participen y demuestren comprensión, así que conviene que cada integrante pueda responder también las preguntas de las otras partes.

**Antes de exponer:**

- Ejecutar el notebook completo con los pesos guardados (~8 min con GPU) para tener `demo()` lista.
- Probar la demo con ruido en una foto concreta y elegirla de antemano: YOLO acierta solo el 15,3 % de las fotos con ruido, así que lo esperable es que falle, pero conviene comprobarlo.

**Guion sugerido:**

| Parte | Quién | Tiempo | Contenido | Apoyo |
| --- | --- | --- | --- | --- |
| 1. Problema y datos | Integrante 1 | 3 min | Para qué sirve contar el monto. Dataset (6.021 fotos, 5 denominaciones). Hallazgo de las ráfagas cada 6 s y partición por bloques: 0 gemelas en prueba frente a 41 con una partición aleatoria | `02_ejemplos`, tabla de particiones |
| 2. Método clásico | Integrante 2 | 3 min | Los cuatro pasos (fondo, máscara, Hough, SVM); cómo se eligieron los parámetros en validación; qué características usa el SVM | `04_etapas_clasico`, `04_malla_detector`, `07_espacio_caracteristicas` |
| 3. YOLO | Integrante 3 | 3 min | Por qué un detector y por qué la variante *nano*; *fine-tuning* desde COCO; *augmentation* solo en entrenamiento; curvas y umbral τ = 0,7 | `05_entrenamiento_yolo` |
| 4. Resultados | Integrante 4 | 4 min | Tabla por condición: YOLO gana en C1, C2 y control y el clásico en C3 y C4. Intervalos del *bootstrap*. Tiempos, recursos y curva de datos | `06_resultados_condiciones`, `06_matrices_confusion`, `06_curva_datos` |
| 5. Demostración | Integrante 3 o 4 | 1,5 min | `demo()` con una foto original y la misma foto con `"ruido"`: entrada, detecciones, monto y tiempo de cada método | Notebook en vivo |
| 6. Errores y conclusión | Integrante 1 o 2 | 1,5 min | Por qué falla cada uno (Grad-CAM, aciertos y errores) y cuándo conviene cada enfoque | `07_gradcam`, `07_aciertos_errores` |

**Preguntas probables y respuestas:**

1. **¿Por qué no repartieron las fotos al azar?** Porque se tomaron en ráfagas cada 6 s con las mismas monedas. Al azar, 41 fotos de prueba tendrían una casi idéntica en entrenamiento y los resultados estarían inflados. Con bloques de captura hay 0.
2. **¿YOLO no tenía *data augmentation*? ¿Por qué falla tanto con ruido?** Su *augmentation* cambia brillo, saturación y tono de forma global, voltea, escala y traslada, pero no agrega ruido, desenfoque, dominantes de color por canal ni gradientes. Con ruido y desenfoque lee como 10c 492 de las 527 monedas de 5c. Entrenarlo con esas alteraciones es la mejora obvia, pero no se probó.
3. **¿Por qué el clásico resiste tan bien la iluminación?** Porque divide la imagen por el fondo estimado, lo que compensa exposición, dominante de color y gradiente, y porque usa colores promediados por zona. Pierde 2,7 puntos frente a 15,9 de YOLO.
4. **¿No es injusto que C3 y C4 sean simuladas?** Es una limitación reconocida. Pero se aplicaron igual a los dos métodos, sobre las mismas fotos de C1, con semilla fija, y nunca se usaron para ajustar nada. Medir con fotos reales en otras condiciones requeriría una nueva captura.
5. **¿Las diferencias son reales o dependen de qué fotos tocaron?** Se calcularon intervalos de confianza al 95 % por *bootstrap* pareado. En las cinco condiciones el intervalo de la diferencia no contiene el 0.
6. **¿Por qué el mAP@0,5:0,95 del clásico es tan bajo si acierta casi todos los montos?** Su caja sale del círculo de Hough y es menos ajustada que la de YOLO (0,755 frente a 0,944 en C1). Para contar el dinero basta con detectar cada moneda con IoU ≥ 0,5, y ahí su F1 es 0,993.
7. **¿Cómo eligieron los parámetros del clásico?** Con validación, nunca con prueba. Una malla de 24 combinaciones de Hough y 8 de watershed elegida por F1 de detección. Para el SVM, C, gamma y el umbral τ se eligieron minimizando el error del monto.
8. **¿Por qué YOLO11n y no un modelo más grande?** Las monedas son objetos grandes y simples, y el modelo más chico ya acierta el 100 % en la referencia. Además se podía entrenar sin GPU. No se probó si un modelo mayor sería más robusto al ruido.
9. **¿Los tiempos son comparables?** Sí: ambos se midieron en la misma CPU (i5-11400H) con un solo hilo, y el clásico tarda 25 ms frente a 31 de YOLO. YOLO se midió además con 6 hilos (30 ms) y en GPU (8,9 ms). El clásico no usa GPU.
10. **¿El clásico necesita menos datos o anotaciones?** No en este problema. Necesita la denominación de cada moneda, igual que YOLO, y usa los círculos anotados para etiquetar sus detecciones. YOLO con 435 fotos (95,9 % de montos exactos) superó al clásico con 4.351 (93,3 %).
11. **¿Por qué la curva del clásico sube y baja?** Hay una sola muestra por tamaño y Hough no aprende de los datos: solo el SVM cambia. Las diferencias por debajo del 50 % no son concluyentes.
12. **¿Qué pasaría con otro fondo, otra cámara o monedas apiladas?** No se midió. El clásico depende de la distancia fija (usa el radio en píxeles) y del fondo claro. YOLO aprendió con un solo escenario. Casi no hay monedas apiladas en el dataset.
13. **¿Qué muestra Grad-CAM y qué tan confiable es?** Muestra qué regiones aumentan el puntaje de la clase detectada. En los aciertos suele marcar el relieve de la moneda. En el error de C2 marca la moneda vecina. Sobre un detector es una aproximación: se lee como indicio, no como prueba.
14. **Entonces, ¿cuál usarían?** Con cámara fija y luz controlada, YOLO (100 % en C1 y 99,2 % con monedas en contacto). Con luz o cámara variables, el clásico tal como están los modelos, aunque ninguno alcanza para exigir el monto exacto. Con hardware muy limitado o si hay que explicar cada decisión, el clásico.
