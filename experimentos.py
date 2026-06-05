import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def mostrar(X, c=None, centroids=None, i=0, j=0, alpha=0.8):
    cmap_bold = ListedColormap(["blue", "coral", "yellow", "green", "red"])

    # Figura
    plt.figure(figsize=(9,7))

    # Puntos
    plt.scatter(
        X.iloc[:, i], X.iloc[:, j],
        c=c, cmap=cmap_bold, s=40, alpha=alpha, edgecolor="k", linewidth=0.4
    )

    # Centroides
    if centroids is not None:
        plt.scatter(
            centroids[:, i], centroids[:, j],
            marker="*", s=500, c=range(centroids.shape[0]), cmap=cmap_bold, edgecolor="black", linewidth=1.5
        )

    # Ejes
    plt.xlabel(X.columns[i])
    plt.ylabel(X.columns[j])

    # Título
    plt.title(f"{X.columns[i]} vs {X.columns[j]}")

    plt.tight_layout()
    plt.show()

# Función para calcular métricas de KMeans para distintos valores de k
def probar_kmeans(datos, k_min=2, k_max=10):
    resultados = []
    
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas = kmeans.fit_predict(datos)
        
        # Métricas
        silueta = silhouette_score(datos, etiquetas)
        davies = davies_bouldin_score(datos, etiquetas)
        calinski = calinski_harabasz_score(datos, etiquetas)
        coste = kmeans.inertia_ 
        
        resultados.append({
            'k': k,
            'Coste': coste,
            'Silhouette': silueta,
            'Davies_Bouldin': davies,
            'Calinski_Harabasz': calinski
        })
    
    return pd.DataFrame(resultados)


from sklearn.decomposition import PCA
import seaborn as sns
# Función para ver cómo se distribuyen los clústeres en las dos primeras componentes principales de PCA
def biplot(datos, etiquetas, nombres_vars, escala=4.0):
    pca = PCA(n_components=2)
    datos_pca = pca.fit_transform(datos)
    
    var_explicada = pca.explained_variance_ratio_ * 100

    df_plot = pd.DataFrame(data=datos_pca, columns=['PC1', 'PC2'])
    df_plot['Cluster'] = etiquetas

    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        x='PC1', y='PC2', 
        hue='Cluster', 
        data=df_plot, 
        palette='tab10',
        s=40, alpha=0.7,
        edgecolor='k' 
    )

    vectores = pca.components_.T
    
    for i, v in enumerate(vectores):
        x_flecha = v[0] * escala
        y_flecha = v[1] * escala
        plt.arrow(0, 0, x_flecha, y_flecha, 
                  head_width=0.05, head_length=0.05, linewidth=1, color='darkred')
        plt.text(x_flecha * 1.15, y_flecha * 1.15, 
                 nombres_vars[i], 
                 color='black', ha='center', va='center', fontsize=11, weight='bold')

    plt.title(f'Biplot PCA (Varianza total: {sum(var_explicada):.2f}%)', fontsize=14)
    plt.xlabel(f'Componente 1 ({var_explicada[0]:.2f}%)')
    plt.ylabel(f'Componente 2 ({var_explicada[1]:.2f}%)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

# Función para calcular métricas de GMM para distintos valores de k
def probar_gmm(datos, n_min=2, n_max=10):
    resultados = []
    
    for n in range(n_min, n_max + 1):
        gmm = GaussianMixture(n_components=n, covariance_type='full', random_state=42)
        etiquetas = gmm.fit_predict(datos)
        
        # Métricas
        aic = gmm.aic(datos) 
        bic = gmm.bic(datos) 
        silueta = silhouette_score(datos, etiquetas)
        davies = davies_bouldin_score(datos, etiquetas)
        calinski = calinski_harabasz_score(datos, etiquetas)
        
        resultados.append({
            'n_components': n,
            'AIC': round(aic, 2),
            'BIC': round(bic, 2),
            'Silhouette': round(silueta, 3),
            'Davies_Bouldin': round(davies, 2),
            'Calinski_Harabasz': round(calinski, 2)
        })
        
    return pd.DataFrame(resultados)


from sklearn.cluster import AgglomerativeClustering
# Función para calcular métricas de clustering jerárquico aglomerativo para distintos valores de k
def probar_jerarquico(datos, n_min=2, n_max=10):
    resultados = []
    
    for n in range(n_min, n_max + 1):
        model = AgglomerativeClustering(n_clusters=n, linkage='ward', metric='euclidean')
        etiquetas = model.fit_predict(datos)
        
        # Métricas 
        silueta = silhouette_score(datos, etiquetas)
        davies = davies_bouldin_score(datos, etiquetas)
        calinski = calinski_harabasz_score(datos, etiquetas)
        
        resultados.append({
            'n_clusters': n,
            'Silhouette': round(silueta, 3),        
            'Davies_Bouldin': round(davies, 2),     
            'Calinski_Harabasz': round(calinski, 2) 
        })
        
    return pd.DataFrame(resultados)



