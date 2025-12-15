# Análisis de Sentimientos en Tweets de Aerolíneas

## Descripción
Este proyecto implementa un modelo de Procesamiento de Lenguaje Natural (NLP) para clasificar tweets relacionados con aerolíneas en tres categorías: positivo, neutral y negativo**. Se utiliza un enfoque basado en **TF-IDF** y modelos supervisados para lograr una clasificación precisa.

## Objetivos
- Analizar el sentimiento de los clientes hacia aerolíneas.
- Comparar diferentes algoritmos de clasificación.
- Optimizar hiperparámetros para mejorar el rendimiento.

## Dataset
- Fuente: [Airline Tweets Dataset](https://www.kaggle.com/crowdflower/twitter-airline-sentiment)
- Tamaño: 14,640 tweets.
- Distribución:
  - Negativo: 62.69%
  - Neutral: 21.17%
  - Positivo: 16.14%

## Tecnologías
- Python 3
- Librerías: numpy, pandas, scikit-learn, seaborn, matplotlib, joblib

## Exploración de Datos
Se realizaron visualizaciones para entender la distribución de sentimientos y motivos negativos.

## Modelos Probados
- Dummy Classifier (baseline)
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVC

##  Resultados Principales
| Modelo               | F1 (Test) | Accuracy (Test) |
|----------------------|-----------|-----------------|
| Dummy Classifier     | 0.48      | 0.62            |
| Multinomial NB       | 0.55      | 0.65            |
| Logistic Regression  | 0.75      | 0.76            |
| Linear SVC           | 0.77      | 0.78            |

Los mejores modelos fueron Linear SVC y Logistic Regression.

##  Optimización de Hiperparámetros
- Logistic Regression: C=5, penalty=l2
- Linear SVC: C=0.8, penalty=l2, loss=squared_hinge, class_weight=balanced

##  Visualizaciones
Se generaron gráficos comparativos de F1 y Recall para todos los modelos.

##  Cómo Ejecutar
bash
# Clonar el repositorio
git clone https://github.com/usuario/airline-sentiment-nlp.git
cd airline-sentiment-nlp

# Crear entorno virtual
python -m venv venv
source venv/bin/activate   # En Linux/Mac
venv\Scripts ctivate      # En Windows

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el script principal
python src/train_model.py
```

## Ejemplo de Predicción
python
from joblib import load
model = load('models/linear1_pipe.joblib')
new_tweet = ['good flight']
print(model.predict(new_tweet))  # Output: ['positive']
```

## Licencia
Este proyecto se distribuye bajo la licencia MIT.
