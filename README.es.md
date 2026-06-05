# Segmentación de perfiles turísticos con clustering

> 🇬🇧 [English version](README.md)

Proyecto de aprendizaje no supervisado — Máster en Ciencia de Datos, Universidad de Granada.

Este proyecto aplica técnicas de clustering para segmentar a viajeros en perfiles de comportamiento diferenciados, a partir de cómo valoran distintas categorías de lugares turísticos. El objetivo es descubrir segmentos de mercado latentes que puedan servir para sistemas de recomendación personalizados y marketing dirigido, sin usar ninguna etiqueta previa.

## Resumen

El análisis trabaja sobre el dataset **Travel Review Ratings** (~5.450 usuarios, 24 variables numéricas), donde cada variable es la valoración media de un usuario (0–5) para una categoría de lugar: iglesias, playas, museos, restaurantes, centros comerciales, gimnasios, etc.

Se aplican y comparan tres familias de clustering para comprobar si la estructura encontrada es estable entre métodos:

- **K-Means** (basado en centroides)
- **Gaussian Mixture Models** (basado en distribuciones, con PCA previo)
- **Clustering jerárquico aglomerativo** (basado en conectividad, enlace de Ward)

El número óptimo de clústeres se elige usando varias métricas de validez interna (silueta, Davies–Bouldin, Calinski–Harabasz, además de AIC/BIC para GMM), combinadas con la interpretabilidad de los perfiles resultantes.

## Resultados principales

Los tres algoritmos convergen de forma independiente en **k = 4** como número óptimo de clústeres, lo que es una señal sólida de que la segmentación refleja una estructura real de los datos y no un artefacto de un método concreto. Los cuatro perfiles de turista identificados son:

| Perfil | Caracterizado por |
|--------|-------------------|
| **Urbano y artístico** | Hoteles, bares de zumos, comida rápida, galerías de arte |
| **Ocio y consumo** | Restaurantes, centros comerciales, bares/pubs, zoológicos |
| **No urbano** | Resorts, playas, miradores, monumentos, jardines |
| **Cultura y naturaleza** | Teatros, museos, parques, playas |

Tanto GMM como el clustering jerárquico recuperan esencialmente los mismos cuatro perfiles hallados por K-Means, lo que confirma la estabilidad de la solución. Un análisis de sub-clustering del grupo más grande reveló dos sub-segmentos de comportamiento más finos (ocio social frente a consumo cultural y saludable).

## Flujo de trabajo

El análisis sigue un pipeline completo de aprendizaje no supervisado:

1. **EDA y limpieza** — tratamiento de valores nulos, duplicados, outliers y una columna mal registrada.
2. **Transformación** — transformación logarítmica de las variables muy asimétricas, seguida de escalado Min-Max para que las distancias no estén dominadas por la escala.
3. **Reducción de dimensionalidad** — PCA aplicado solo donde es necesario (GMM), preservando la interpretabilidad en el resto.
4. **Modelado** — las tres familias de clustering anteriores, cada una ajustada sobre un rango de k.
5. **Perfilado** — mapas de calor con las medias por clúster para traducir los grupos en perfiles legibles desde el punto de vista de negocio.

## Estructura del repositorio

```
.
├── README.md          # Versión en inglés
├── README.es.md       # Este archivo (español)
├── Trabajo.ipynb      # Notebook principal (análisis y resultados completos)
├── eda.ipynb          # Análisis exploratorio extendido
└── experimentos.py    # Funciones auxiliares (métricas, gráficos, biplot PCA)
```

## Tecnologías

Python, con `scikit-learn`, `pandas`, `numpy`, `matplotlib` y `seaborn`.

## Fuente de datos

[Travel Review Ratings](https://archive.ics.uci.edu/dataset/485/tarvel+review+ratings) — UCI Machine Learning Repository (también disponible en [Kaggle](https://www.kaggle.com/datasets/ishbhms/travel-review-ratings)).

## Limitaciones y líneas futuras

El dataset contiene solo valoraciones de comportamiento, sin información demográfica (edad, origen, etc.), lo que limita hasta dónde se puede caracterizar cada perfil. Incorporar datos demográficos sería un paso natural para enriquecer la segmentación.

## Autor

Pablo González Gómez — [LinkedIn](https://www.linkedin.com/in/pablo-gonzalez-gomez)
