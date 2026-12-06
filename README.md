# Reconocimiento de cinco vocales del alfabeto manual estadounidense

**Asignatura:** TLY1102 · Técnicas Avanzadas de Machine Learning I  
**Evaluación:** Examen Final Transversal  
**Autor:** Carlos Navarrete  
**Notebook:** `EFT_TLY1102_Vocales_ASL_Carlos_Navarrete`

## 1. Descripción del problema y objetivos

El proyecto desarrolla un prototipo que recibe una imagen estática de una mano y predice cuál de cinco vocales del alfabeto manual estadounidense (ASL) representa: **A, E, I, O o U**. El caso de uso es una herramienta de práctica en la que un estudiante pueda comparar la vocal que intentó representar con la predicción del modelo.

Una predicción incorrecta puede reforzar una asociación equivocada. Por eso, además de medir el porcentaje total de aciertos, interesa saber **qué vocales reconoce el modelo, cuáles confunde y qué ocurre cuando recibe imágenes diferentes de las del entrenamiento**.

**Objetivo general.** Construir y evaluar un clasificador de imágenes de las cinco vocales, comparar un modelo MLP con distintas configuraciones de CNN y seleccionar el modelo final mediante resultados de validación.

**Variante propia.** Se redujo el problema original de 24 clases de Sign Language MNIST a las cinco vocales. El alcance comprende imágenes individuales de estos cinco gestos estáticos. La interpretación de palabras, movimientos y secuencias queda fuera del proyecto.

### Justificación del dataset

Se escogió **Sign Language MNIST** porque se había trabajado con él durante el semestre, contiene ejemplos etiquetados de las cinco vocales y permite comparar los modelos usando exactamente las mismas imágenes y particiones. Además, su formato de 28 × 28 píxeles permite estudiar una diferencia concreta entre las arquitecturas: el MLP recibe los píxeles como un vector, mientras que la CNN conserva su disposición espacial para aprender patrones locales de la mano.

### Indicadores de éxito

| Indicador | Meta del proyecto | Motivo |
|---|---:|---|
| F1 macro | ≥ 95 % | Combina precisión y recall por vocal y asigna el mismo peso a las cinco clases. |
| Recall mínimo por vocal | ≥ 90 % | Permite identificar si alguna vocal se reconoce con dificultad, incluso cuando el accuracy global es alto. |

Estas metas se definieron para evaluar el prototipo. También se reportaron accuracy, precisión, recall y matrices de confusión para interpretar los resultados.

## 2. Metodología CRISP-DM

| Fase | Aplicación en el proyecto |
|---|---|
| Comprensión del negocio | Se definieron el caso de uso educativo, las cinco vocales, el alcance y los indicadores de éxito. |
| Comprensión de los datos | Se revisaron las etiquetas, la distribución de clases, las dimensiones y ejemplos visuales de cada vocal. |
| Preparación de los datos | Se filtraron y remapearon las clases, se verificaron duplicados, se separaron las particiones y se normalizaron los píxeles. |
| Modelado | Se entrenó un MLP, una CNN base y tres variantes de CNN con cambios controlados. |
| Evaluación | Se seleccionó el modelo con validación y se compararon los finalistas mediante métricas, curvas, matrices de confusión y análisis de errores. |
| Despliegue del prototipo | Se guardó y recargó el modelo, se realizaron predicciones desde archivos de imagen y se probó su funcionamiento con 30 imágenes externas. |

## 3. Fuente, exploración y preparación de los datos

El dataset contiene imágenes en escala de grises de **28 × 28 píxeles**. Cada fila del CSV representa una imagen mediante su etiqueta y 784 intensidades. El archivo original de entrenamiento contiene 27.455 imágenes y el de prueba contiene 7.172. Después de filtrar las cinco vocales quedaron **5.602 imágenes de desarrollo** y **1.629 de prueba oficial**. [Fuente: Sign Language MNIST en Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)

Se verificó que los archivos tuvieran las columnas esperadas, que los valores de píxel estuvieran entre 0 y 255 y que no hubiera valores faltantes. Se revisaron ejemplos de cada vocal y se compararon las huellas digitales de los píxeles. En los datos filtrados se encontraron **cero duplicados exactos** dentro de cada partición oficial y **cero coincidencias exactas** entre desarrollo y prueba. Esta revisión detecta copias idénticas; imágenes similares pueden tener huellas distintas.

### Etiquetas y particiones

Se conservó la prueba oficial. Sobre las 5.602 imágenes de desarrollo se realizó una división estratificada con **semilla 1102**, reservando el 20 % para validación. Las etiquetas originales se convirtieron a índices consecutivos del 0 al 4 para hacerlas corresponder con las cinco salidas del modelo.

| Vocal | Etiqueta original | Índice del modelo | Entrenamiento | Validación | Prueba oficial |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0 | 901 | 225 | 331 |
| E | 4 | 1 | 765 | 192 | 498 |
| I | 8 | 2 | 929 | 233 | 288 |
| O | 14 | 3 | 957 | 239 | 246 |
| U | 20 | 4 | 929 | 232 | 266 |
| **Total** | | | **4.481** | **1.121** | **1.629** |

Las intensidades se dividieron por 255 para llevarlas al intervalo `[0, 1]`. La entrada se organizó con la forma `(28, 28, 1)`, donde el último valor representa el canal de grises.

En prueba hay 498 imágenes de E y 246 de O. Por ello, cada acierto individual cuenta igual para el accuracy, pero la clase E tiene aproximadamente el doble de oportunidades de contribuir al resultado global. El F1 macro permite complementar esa lectura dando el mismo peso a cada vocal.

## 4. Modelado, regularización y selección

### Arquitecturas

- **MLP.** Aplana la imagen en un vector de 784 valores y utiliza una capa densa de 64 unidades. Sirve como referencia para evaluar cuánto cambia el desempeño al incorporar convoluciones. Tiene 50.565 parámetros.
- **CNN base.** Utiliza dos bloques convolucionales de 12 y 24 filtros de 3 × 3 con activación ReLU y *max pooling*. La resolución espacial pasa de 28 × 28 a 14 × 14 y luego a 7 × 7. Una capa densa de 64 unidades combina las características aprendidas. Tiene 78.389 parámetros.
- **Variantes de CNN.** Mantienen la arquitectura de la CNN base. Se probaron dos tasas de dropout y, en un experimento separado, traslaciones aleatorias durante el entrenamiento.

Los modelos utilizan una salida *softmax* de cinco clases. La función de pérdida fue `sparse_categorical_crossentropy` porque cada imagen tiene una sola clase real representada por un índice entero.

### Condiciones de entrenamiento

Se utilizó el optimizador Adam con tasa de aprendizaje de **0,001**, lotes de **64** y un máximo de **18 épocas**. Todos los experimentos compartieron las particiones y el criterio de parada temprana: monitorear la pérdida de validación, esperar tres épocas sin mejora y restaurar los pesos de la mejor época.

Para estudiar el dropout se cambió únicamente su tasa dentro de la misma CNN. El dropout desactiva aleatoriamente parte de las unidades de la capa densa durante el entrenamiento. En el experimento de traslación se desplazaron las imágenes hasta un 5 % para estudiar el efecto de pequeñas variaciones de encuadre.

### Resultados de validación

| Experimento | F1 macro de validación | Pérdida de validación con los pesos restaurados | Mejor época / épocas ejecutadas |
|---|---:|---:|---:|
| MLP | 99,74 % | 0,034352 | 17 / 18 |
| CNN base | 100 % | 0,000619 | 18 / 18 |
| CNN con dropout de 0,2 | 100 % | 0,000622 | 12 / 15 |
| **CNN con dropout de 0,4** | **100 %** | **0,000231** | **18 / 18** |
| CNN con traslación | 100 % | 0,000324 | 17 / 18 |

### ¿Por qué se seleccionó la CNN con dropout de 0,4?

El criterio definido antes de evaluar la prueba oficial consistió en **maximizar el F1 macro de validación** y, en caso de empate, **escoger el modelo con menor pérdida de validación**.

Las cuatro CNN acertaron todas las imágenes de validación, por lo que obtuvieron el mismo F1 macro. Aun cuando dos modelos predicen la misma vocal, pueden asignar distintos puntajes a la clase correcta. La pérdida permite distinguir esa diferencia. La CNN con dropout de 0,4 obtuvo la menor pérdida, **0,000231**, y quedó seleccionada para el prototipo.

Las curvas del notebook permiten revisar cómo evolucionó cada configuración. Por ejemplo, la CNN con dropout de 0,2 alcanzó su menor pérdida en la época 12. Después de tres épocas sin mejora, el entrenamiento se detuvo y se recuperaron los pesos de esa época.

## 5. Evaluación sobre la prueba oficial

Una vez seleccionado el modelo, se evaluaron tres finalistas sobre las mismas **1.629 imágenes**: el MLP, la CNN base y la CNN con dropout de 0,4. La precisión, el recall y el F1 de la tabla corresponden a promedios macro.

| Modelo | Accuracy | Precisión macro | Recall macro | F1 macro | Recall mínimo por vocal | Errores |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 95,03 % | 95,31 % | 93,70 % | 94,06 % | 76,83 % | 81 |
| CNN base | 99,14 % | 99,43 % | 98,86 % | 99,13 % | 94,31 % | 14 |
| **CNN con dropout de 0,4** | **100 %** | **100 %** | **100 %** | **100 %** | **100 %** | **0** |

### Interpretación de los errores

El **MLP** superó el 95 % de accuracy, pero reconoció solo **189 de las 246 imágenes de la vocal O**. Su recall para O fue de **76,83 %**, por debajo de la meta del 90 %. Este caso muestra por qué era importante revisar el desempeño de cada vocal además de la cifra global.

La **CNN base** redujo los errores de 81 a 14. Los 14 correspondieron a imágenes cuya vocal real era O, y en 13 de ellas predijo E. La matriz de confusión permitió localizar esa dificultad concreta.

La **CNN con dropout de 0,4** corrigió esos 14 errores y conservó los aciertos de la CNN base. Su F1 macro aumentó **0,87 puntos porcentuales** respecto de la base. Ambas CNN cumplieron los dos indicadores del proyecto en la prueba oficial.

### Auditoría e interpretación visual

Se dividieron las imágenes de prueba según su brillo medio, usando como umbral la mediana del entrenamiento. El modelo seleccionado registró cero errores en las 876 imágenes del grupo de brillo alto y en las 753 del grupo de brillo bajo. El brillo incluye la mano y el fondo. Además, los archivos carecen de identificadores personales, por lo que esta evaluación no permite extraer conclusiones sobre diferencias entre personas.

También se generaron mapas **Grad-CAM** y se ocultaron regiones de 6 × 6 píxeles para observar cómo cambiaba el puntaje de la predicción. En los ejemplos examinados, ocultar la zona resaltada no produjo una caída claramente mayor que ocultar una zona de menor activación. Los mapas permiten explorar la respuesta de la red, pero estos casos no bastan para afirmar que una región concreta de la mano determinó la decisión.

## 6. Funcionamiento del prototipo e imágenes nuevas

Se guardó el modelo seleccionado y se volvió a cargar para comprobar que reprodujera las predicciones de la prueba oficial. La función de inferencia recibe una imagen, la convierte a escala de grises, la adapta a 28 × 28 píxeles, normaliza sus intensidades y devuelve la vocal con el puntaje más alto. El notebook incluye una demostración desde archivos PNG.

Después se pasaron por el mismo modelo **30 fotografías e ilustraciones externas**. La vocal esperada se obtuvo del nombre de cada archivo. Estas imágenes se utilizaron después de la selección para observar qué ocurría al cambiar las condiciones de entrada. La galería final del notebook muestra las 30 imágenes con su vocal real y su predicción.

| Resultado del modelo seleccionado | Prueba oficial | Imágenes externas |
|---|---:|---:|
| Aciertos | 1.629 de 1.629 | 11 de 30 |
| Accuracy | 100 % | 36,7 % |
| F1 macro | 100 % | 27,0 % |
| Recall mínimo por vocal | 100 % | 0 % |

En las imágenes externas, el modelo acertó **0 de 8 A, 0 de 6 E, 3 de 4 I, 7 de 7 O y 1 de 5 U**. Aunque reconoció las siete O, predijo esa vocal 20 veces. Por ello, su recall para O fue del **100 %** y su precisión fue del **35 %**.

La colección externa incluye dibujos y fotografías con diferencias de fondo, encuadre y tamaño de la mano. Al reducir cada imagen a 28 × 28 píxeles, algunos detalles de los dedos pueden perderse. Estas diferencias son una explicación posible de la caída observada. Las 30 imágenes permiten describir el comportamiento del prototipo en esta colección, pero no aislar la causa de cada error.

## 7. Conclusiones, limitaciones y recomendación

La CNN con dropout de 0,4 fue la configuración seleccionada porque obtuvo la menor pérdida entre las CNN empatadas en F1 macro de validación. En la prueba oficial superó a la CNN base y al MLP, alcanzó los dos indicadores del proyecto y reconoció correctamente las cinco vocales.

La prueba externa delimitó el alcance de ese resultado. El modelo pasó de reconocer todas las imágenes oficiales a acertar 11 de 30 imágenes nuevas, con una tendencia a predecir O. Por ello, su desempeño respalda una demostración en condiciones similares a Sign Language MNIST. Para utilizarlo como herramienta educativa con fotografías de estudiantes, sería necesario evaluarlo con distintos participantes, fondos y condiciones de captura.

El prototipo siempre devuelve una de las cinco vocales y su puntaje *softmax* no está calibrado como probabilidad de acierto. Además, los experimentos utilizaron una sola semilla y el conjunto oficial de prueba ya se había usado en evaluaciones anteriores del semestre. En este examen, la selección del modelo se realizó con la partición de validación.

## 8. Cómo reproducir el proyecto

1. Abrir `EFT_TLY1102_Vocales_ASL_Colab.ipynb` en Google Colab.
2. Seleccionar **Entorno de ejecución → Ejecutar todas**.
3. El notebook descarga los CSV públicos de Kaggle si faltan. También puede leer `sign_mnist_train.csv` y `sign_mnist_test.csv` desde el directorio de trabajo, `data/` o `../data/`.
4. Revisar la tabla de validación, las curvas de entrenamiento, las matrices de confusión y la demostración del prototipo. Las 30 imágenes externas están incluidas en el notebook y aparecen en la galería final.

Los resultados del informe corresponden a la ejecución de referencia guardada en el notebook, realizada con Python 3.12, TensorFlow 2.18 y semilla 1102. Cada ejecución vuelve a entrenar los modelos y calcula sus propias métricas. Durante el proceso se generan los modelos, figuras y archivos de evidencia indicados en el anexo.

## Anexo de trazabilidad

| Etapa | Decisión o prueba realizada | Resultado y evidencia |
|---|---|---|
| Definición del problema | Limitar el reconocimiento a las vocales A, E, I, O y U. | Se definieron cinco salidas, su correspondencia con las etiquetas originales y dos indicadores de éxito. |
| Preparación de datos | Filtrar las vocales, revisar integridad, comparar hashes y separar validación con semilla 1102. | Se obtuvieron 4.481 imágenes de entrenamiento, 1.121 de validación y 1.629 de prueba. Evidencias en `fuentes.csv`, `distribucion.csv` y `particiones.csv`. |
| Comparación de arquitecturas | Entrenar un MLP y una CNN base con las mismas particiones y presupuesto de entrenamiento. | El MLP cometió 81 errores en prueba y la CNN base cometió 14. Evidencias en `prueba.csv` y `matrices.png`. |
| Regularización y ajuste | Probar dropout de 0,2 y 0,4 manteniendo la arquitectura de la CNN. Evaluar la traslación en una variante separada. | Se registraron parámetros, épocas y métricas de validación en `bitacora_validacion.csv`, junto con el historial de cada entrenamiento. |
| Selección del modelo | Aplicar el criterio de mayor F1 macro y usar la menor pérdida de validación para resolver el empate. | Se seleccionó `CNN_d40`. La decisión y el orden de las clases se guardaron en `seleccion.json`. |
| Evaluación y análisis de errores | Comparar los tres finalistas y revisar métricas por vocal, matrices, brillo y mapas de activación. | La CNN seleccionada corrigió los 14 errores de la base. Evidencias en `por_vocal.csv`, `auditoria.csv` y `explicacion.png`. |
| Verificación del prototipo | Guardar y recargar el modelo para realizar predicciones desde archivos de imagen. | Se comprobó que reprodujera las predicciones de prueba después de la recarga. La demostración está en la sección 6 del notebook. |
| Prueba con imágenes externas | Aplicar el modelo seleccionado a 30 imágenes nuevas y registrar la predicción de cada una. | Se obtuvieron 11 aciertos y un F1 macro del 27,0 %. Las predicciones se encuentran en `predicciones_externas.csv` y en la galería final del notebook. |
