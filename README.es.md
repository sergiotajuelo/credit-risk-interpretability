[English](README.md) | **Español**

# Interpretabilidad en riesgo de crédito

Comparación de modelos interpretables (EBM y GAMI-Net) con un modelo de caja negra (XGBoost) explicado post hoc, aplicada al riesgo de crédito. Es el Trabajo Final de Grado de Ingeniería Informática de la Universitat Oberta de Catalunya (UOC). En desarrollo.

## Dataset

FICO HELOC desde OpenML (ID 45553, versión FICO-HELOC-cleaned), con 9871 solicitudes de crédito. Se descarga automáticamente la primera vez que se ejecuta el código, así que el repositorio no guarda ficheros de datos.

## Requisitos

- Python 3.10, porque PiML, que se usa para GAMI-Net, solo publica paquetes hasta Python 3.10.
- [uv](https://docs.astral.sh/uv/) para gestionar el entorno (en macOS: `brew install uv`).
- En macOS, la librería OpenMP que cargan XGBoost y LightGBM (`brew install libomp`).

Probado en macOS con Apple Silicon.

## Instalación y ejecución

Desde la raíz del repositorio, crea el entorno desde cero e instala las dependencias:

```bash
uv python install 3.10
```

```bash
uv venv --python 3.10 .venv
```

```bash
uv pip install --python .venv -r requirements.txt
```

Opcionalmente, instala las herramientas de desarrollo (ruff, para formato y lint):

```bash
uv pip install --python .venv -r requirements-dev.txt
```

Comprueba el entorno:

```bash
.venv/bin/python smoke_test.py
```

`smoke_test.py` descarga HELOC, hace una partición estratificada 80/20 (semilla 42) y entrena regresión logística, XGBoost, EBM y GAMI-Net con hiperparámetros por defecto, mostrando el AUC de test y el tiempo de entrenamiento de cada modelo. Solo comprueba que el entorno funciona; no es una comparación de modelos.

## Ejecución del experimento

```bash
.venv/bin/python run.py
```

`run.py` es el único punto de entrada. Descarga el dataset, hace una partición estratificada 60/20/20 en entrenamiento, calibración y test (semilla 42), ejecuta el análisis exploratorio, entrena los modelos, los evalúa en el conjunto de test, ajusta el umbral de decisión, calibra las probabilidades, construye conjuntos de predicción conforme, mide la calidad de las explicaciones y genera contrafactuales. Durante la ejecución muestra cada paso y los resultados principales. Las figuras se dibujan a 15 cm de ancho, el que tienen en la memoria.

El paso de partición genera:

- `results/figures/partition/fig_particion.png` y `results/tables/partition/tabla_particion.csv`: tamaño de cada conjunto y número de solicitudes Good y Bad.

El análisis exploratorio es descriptivo y usa el dataset completo (9871 solicitudes); no se toma ninguna decisión de modelado a partir de él. Los códigos especiales (-7, -8, -9, y el valor fuera de rango 9 en `MaxDelq2PublicRecLast12M`) se tratan como ausentes en las figuras y se resumen en una tabla aparte. Genera:

- `results/figures/eda/fig_distribucion_por_clase_1.png` y `fig_distribucion_por_clase_2.png`: número de solicitudes Good y Bad y tasa de impago por tramo de cada variable.
- `results/figures/eda/fig_correlacion_objetivo.png` y `results/tables/eda/tabla_correlacion_objetivo.csv`: correlación de Spearman de cada variable con la variable objetivo (Bad = 1).
- `results/figures/eda/fig_correlacion.png`: correlación de Spearman entre las variables.
- `results/tables/eda/tabla_clases_objetivo.csv`: número y porcentaje de solicitudes de cada clase.
- `results/tables/eda/tabla_distribucion_por_clase.csv`: los datos de las figuras de distribución por clase.
- `results/tables/eda/tabla_monotonia_observada.csv`: dirección monótona observada frente a la esperada para cada variable.
- `results/tables/eda/tabla_robustez_monotonia.csv`: las direcciones observadas junto a las que se obtienen solo con el conjunto de entrenamiento.
- `results/tables/eda/tabla_codigos_especiales.csv`: número de casos y tasa de impago de cada código especial.

El paso de entrenamiento ajusta seis modelos con validación cruzada estratificada de 5 bloques sobre el conjunto de entrenamiento: los cuatro modelos principales (regresión logística, XGBoost, EBM y GAMI-Net), y LightGBM y CatBoost, que solo participan en la comparación de rendimiento y en el ajuste del umbral. Cada modelo es un pipeline cuyo primer paso es el codificador de códigos especiales, así que las medianas de sustitución se calculan dentro de cada bloque. La mejor configuración se elige por log-loss y también se registra el AUC. El pipeline final se reentrena con todo el conjunto de entrenamiento. Genera:

- `results/models/{logistic_regression,xgboost,ebm,gaminet,lightgbm,catboost}.joblib`: cada pipeline ajustado con sus mejores hiperparámetros y sus métricas de validación cruzada.
- `results/tables/models/tabla_ajuste_hiperparametros.csv`: mejores hiperparámetros, AUC y log-loss de validación cruzada (media y desviación típica) y tiempo de búsqueda de cada modelo.

Los modelos guardados y las predicciones fuera de bloque, las explicaciones y los contrafactuales en caché se cargan en lugar de recalcularse, así que las siguientes ejecuciones tardan unos 30 segundos. Para reentrenar todos los modelos y renovar la caché:

```bash
.venv/bin/python run.py --retrain
```

El entrenamiento desde cero tarda unos 9-11 minutos en un portátil de 10 núcleos sin GPU, la mayor parte en GAMI-Net.

El paso de evaluación mide los seis modelos guardados solo en el conjunto de test (1975 solicitudes), con Bad como clase positiva. Los hiperparámetros están congelados y el conjunto de calibración no se usa. Calcula AUC, Gini, F1 con un umbral fijo de 0,5, Brier score, log-loss y ECE (10 tramos de igual anchura), cada uno con un intervalo de confianza al 95 % por percentiles a partir de 1000 remuestreos bootstrap (semilla 42). Los remuestreos son los mismos para todos los modelos, lo que da también un intervalo de confianza para la diferencia entre cada modelo y XGBoost; una diferencia es significativa cuando su intervalo no contiene el 0. Genera:

- `results/tables/evaluation/tabla_metricas_o1.csv`: valor e intervalo de confianza de cada métrica para cada modelo.
- `results/tables/evaluation/tabla_metricas_o1_formateada.csv`: los mismos resultados con una fila por modelo y una columna por métrica, como texto con formato numérico español.
- `results/tables/evaluation/tabla_diferencias_xgboost.csv`: diferencia respecto a XGBoost para cada modelo y métrica, con su intervalo de confianza y si es significativa.
- `results/figures/evaluation/fig_diagramas_fiabilidad.png`: diagrama de fiabilidad de los cuatro modelos principales, con el número de solicitudes por tramo.

El paso del umbral elige, para cada uno de los seis modelos, el umbral de decisión con mayor F1 de Bad (de 0,05 a 0,95 con paso 0,01). Usa predicciones fuera de bloque sobre el conjunto de entrenamiento (5 bloques, hiperparámetros congelados), guardadas en caché en `results/cache/`; los modelos de cada bloque son temporales y no sustituyen a los guardados. Después se miden los modelos guardados en el conjunto de test con ese umbral, sobre los mismos remuestreos bootstrap de antes. La primera ejecución tarda unos 4 minutos, la mayor parte en GAMI-Net y EBM. Genera:

- `results/tables/evaluation/tabla_umbrales.csv` y `tabla_umbrales_formateada.csv`: umbral elegido, F1 en test con 0,5 y con el umbral elegido, ganancia, y diferencia respecto a XGBoost, con intervalos de confianza.

El paso de calibración ajusta Platt scaling, regresión isotónica y Venn-ABERS inductivo sobre el conjunto de calibración para cada uno de los cuatro modelos principales, y mide ECE, log-loss y Brier score en el conjunto de test antes y después. Genera:

- `results/tables/calibration/tabla_calibradores.csv` y `tabla_calibradores_formateada.csv`: cada métrica con su intervalo de confianza, y su diferencia respecto al modelo sin calibrar.
- `results/tables/calibration/tabla_anchura_venn_abers.csv`: anchura del intervalo de probabilidad [p0, p1] de Venn-ABERS.
- `results/figures/calibration/fig_fiabilidad_venn_abers.png`: diagramas de fiabilidad antes y después de Venn-ABERS.

El paso conforme construye conjuntos de predicción con MAPIE (método `lac`) para los cuatro modelos principales, con el conjunto de calibración y una cobertura objetivo del 90 %. Genera:

- `results/tables/calibration/tabla_conforme.csv`: cobertura en test, tamaño medio del conjunto y porcentaje de conjuntos con una clase, con dos clases y vacíos.

El paso de explicaciones explica los cuatro modelos principales sobre una muestra estratificada de 200 solicitudes de test (semilla 42), siempre sobre las 23 variables originales. SHAP (`PermutationExplainer`, con 100 solicitudes de entrenamiento como fondo) y LIME (`LimeTabularExplainer` sobre el conjunto de entrenamiento) explican el pipeline completo en los cuatro modelos; la regresión logística, EBM y GAMI-Net tienen además su explicación propia, sumando cada indicadora de código especial a su variable. Mide la fidelidad (cambio de la probabilidad de Bad al sustituir las 3 o 5 variables más importantes por su mediana de entrenamiento, frente a 3 o 5 al azar), la estabilidad (correlación de Spearman con las explicaciones de 10 copias con ruido de cada solicitud), el acuerdo entre métodos (variables comunes entre las 5 más importantes y, entre ellas, con el mismo signo) y la coherencia con el dominio (porcentaje de 16 variables cuyo efecto tiene la dirección esperada según el diccionario de datos de FICO). Las explicaciones se guardan en caché en `results/cache/explanations/`; calcularlas lleva unos 20 minutos. Genera:

- `results/tables/explanations/tabla_calidad_explicaciones.csv` y `tabla_calidad_explicaciones_formateada.csv`: fidelidad, estabilidad y coherencia de cada modelo y método.
- `results/tables/explanations/tabla_acuerdo_metodos.csv`: acuerdo en variables y en signo de cada pareja de métodos.
- `results/tables/explanations/tabla_coherencia_detalle.csv`: correlación y dirección observada de cada variable, modelo y método.
- `results/tables/explanations/tabla_tiempos.csv`: tiempo de cálculo de cada conjunto de explicaciones.
- `results/figures/explanations/fig_calidad_explicaciones.png`: resumen de las métricas.
- `results/figures/explanations/fig_explicacion_ejemplo.png`: explicación SHAP de una misma solicitud denegada según los cuatro modelos (las 10 variables más importantes).

El paso de contrafactuales toma 100 solicitudes de test al azar (semilla 42) entre las que deniegan los cuatro modelos principales (probabilidad de Bad de al menos 0,5) y pide a DiCE (método `random`, una semilla por solicitud) 3 contrafactuales con clase deseada Good. DiCE trabaja sobre el pipeline completo y las 23 variables originales, y cada variable solo puede tomar valores dentro de su rango de valores válidos de entrenamiento, así que no se propone ningún código especial. Hay dos ejecuciones por modelo: libre (todas las variables) y restringida a las 6 variables modificables. Mide el porcentaje de solicitudes con al menos un contrafactual, la validez (contrafactuales que cambian la decisión, tras redondear a enteros), la proximidad (distancia L1 con cada variable dividida por su rango de entrenamiento), el número medio de variables cambiadas, en la ejecución libre el porcentaje de contrafactuales que solo cambian variables modificables y en la restringida el porcentaje de cambios en variables de endeudamiento que van en la dirección que reduce el riesgo. Los contrafactuales se guardan en caché en `results/cache/counterfactuals/`; calcularlos lleva aproximadamente 1 minuto. Genera:

- `results/tables/counterfactuals/tabla_contrafactuales.csv` y `tabla_contrafactuales_formateada.csv`: las métricas de cada modelo y ejecución.
- `results/tables/counterfactuals/tabla_contrafactual_ejemplo.csv`: para una solicitud, sus valores originales y el contrafactual restringido más cercano de cada modelo en las variables que cambian.
- `results/tables/counterfactuals/tabla_tiempos.csv`: tiempo de cálculo de cada ejecución.

Para formatear y revisar el código:

```bash
.venv/bin/ruff format . && .venv/bin/ruff check --fix .
```

## Nota sobre GAMI-Net

GAMI-Net se crea con `n_jobs=1`. Con más hilos el proceso hace segfault, porque torch, scikit-learn y XGBoost cargan runtimes de OpenMP distintos. Este ajuste no cambia el modelo. Por el mismo motivo, torch se limita a un hilo antes de predecir con un GAMI-Net guardado.

## Estructura del repositorio

```
.
├── .gitignore
├── .python-version         Versión de Python que usa uv (3.10)
├── LICENSE
├── README.md
├── README.es.md
├── requirements.txt        Dependencias de ejecución con versión fijada
├── requirements-dev.txt    Herramientas de desarrollo (ruff)
├── ruff.toml               Configuración de formato y lint
├── run.py                  Punto de entrada del experimento
├── smoke_test.py           Comprobación del entorno
└── src/
    ├── __init__.py
    ├── config.py           Constantes: semilla, códigos especiales, direcciones esperadas, rutas de salida
    ├── data.py             Descarga del dataset y partición en entrenamiento, calibración y test
    ├── preprocessing.py    Codificador de códigos especiales
    ├── reporting.py        Estilo de las figuras, formato numérico español y guardado de figuras y tablas
    ├── partition.py        Tamaño y proporción de clases de cada conjunto
    ├── eda.py              Análisis exploratorio
    ├── models.py           Búsqueda de hiperparámetros y entrenamiento
    ├── evaluation.py       Métricas en test, intervalos bootstrap y diagramas de fiabilidad
    ├── threshold.py        Umbral de decisión elegido con predicciones fuera de bloque
    ├── calibration.py      Calibración con Platt, isotónica y Venn-ABERS
    ├── conformal.py        Conjuntos de predicción conforme
    ├── explanations.py     Explicaciones SHAP, LIME y propias, con su caché
    ├── explanation_quality.py  Fidelidad, estabilidad, acuerdo y coherencia de las explicaciones
    └── counterfactuals.py  Contrafactuales de DiCE y su accionabilidad
```

## Licencia

MIT. Ver [LICENSE](LICENSE).
