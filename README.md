# Clasificación de microplásticos en espectros FTIR mediante PCA y distancia de Mahalanobis

Código asociado a la tesis de maestría:

> Avelino Pérez, A. V. (2026). *Microplásticos en placenta: un enfoque multivariado basado en espectroscopía FTIR*. Tesis de Maestría en Ciencias y Tecnologías Biomédicas, Instituto Nacional de Astrofísica, Óptica y Electrónica (INAOE).

El código construye un modelo PCA con espectros FTIR de polímeros de referencia, proyecta espectros de muestras biológicas en ese mismo espacio y evalúa su cercanía a cada grupo polimérico mediante la distancia de Mahalanobis, con la distancia euclidiana como criterio de comparación. Fue validado frente a OriginPro y se ejecuta con herramientas de libre acceso.

## Contenido

| Archivo | Descripción |
|---|---|
| `clasificacion_microplasticos_pca_mahalanobis.ipynb` | Cuaderno para Google Colab, dividido por etapas. |
| `clasificacion_microplasticos_pca_mahalanobis.py` | El mismo código en un solo script. |
| `requirements.txt` | Bibliotecas de Python necesarias. |

## Flujo del análisis

1. **Biblioteca de referencia y PCA:** carga de espectros de referencia, normalización mínimo-máximo, PCA ajustado solo con referencias (4 componentes) y exportación de puntuaciones, cargas y varianza explicada.
2. **Proyección de las muestras biológicas:** normalización, centrado con la media de referencia y proyección sobre las cargas del modelo, sin recalcular el PCA.
3. **Clasificación por distancia de Mahalanobis:** centroides y matrices de covarianza por grupo, regularización de Tikhonov y distancia de cada muestra a cada grupo.
4. **Comparación con distancia euclidiana.**
5. **Visualizaciones:** scree plot, gráficas de puntuaciones y cargas, proyección de muestras y representaciones 3D con elipsoides de Mahalanobis.

## Uso en Google Colab

1. Abre el cuaderno `.ipynb` en Google Colab.
2. Sube a Colab, en la carpeta `/content/`, el archivo de espectros biológicos `Folios_seleccionados.xlsx`.
3. Ejecuta las celdas en orden. En la celda 1.1 se pedirá el archivo Excel de referencias.

### Formato de los archivos de entrada

- **Referencias:** Excel con el número de onda en la primera columna y un espectro por columna. El nombre de cada columna debe terminar con el grupo polimérico, separado por guion, guion bajo o espacio (por ejemplo, `12 PET`).
- **Muestras biológicas:** Excel con el número de onda como índice (primera columna) y un espectro por columna, en el **mismo eje de número de onda** que las referencias.

Los espectros deben estar previamente convertidos a absorbancia, interpolados a un eje común y con corrección de línea base (en la tesis, estas etapas se realizaron en Quasar y Spectragryph).

### Archivos de salida

- `Resultados_PCA_Origin.xlsx`: puntuaciones, cargas, varianza explicada y matriz preprocesada de las referencias.
- `distancias_mahalanobis_folios.xlsx`: distancias de Mahalanobis y puntuaciones de las muestras.
- `distancias_euclidianas_folios.xlsx`: distancias euclidianas de las muestras.

## Datos

Este repositorio **no incluye datos**. Los espectros de referencia provienen de la colección pública FLOPP-e (De Frond, Rubinovitz y Rochman, 2021, *Analytical Chemistry*). Los espectros de las muestras biológicas no se publican para proteger la confidencialidad de las pacientes.

## Requisitos

Python 3 con las bibliotecas de `requirements.txt`. En Google Colab ya vienen instaladas.

## Cómo citar

Si utilizas este código, cita la tesis anterior y este repositorio. GitHub muestra la cita en el botón **"Cite this repository"**.

## Licencia

Distribuido bajo la licencia MIT. Consulta el archivo `LICENSE`.
