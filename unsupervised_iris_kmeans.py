"""
Segmentation non supervisée du jeu de données Iris par partitionnement K-Means.

Ce script reproduit, sous forme exécutable, la démarche présentée dans le
notebook `Unsupervised_Learning_Iris_KMeans_PCA.ipynb` :

    1. chargement et inspection des données ;
    2. standardisation des variables ;
    3. sélection du nombre de groupes par la méthode du coude et le
       coefficient de silhouette ;
    4. ajustement du modèle K-Means retenu (K = 3) ;
    5. projection bidimensionnelle par analyse en composantes principales ;
    6. interprétation des centroïdes dans l'espace des mesures d'origine.

Le script n'utilise aucune variable cible : la structure de regroupement est
découverte uniquement à partir de la géométrie des observations.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Iris.xlsx")
RANDOM_STATE = 42
K_CANDIDATES = [2, 3, 4, 5, 6]
K_FINAL = 3


def load_data(path):
    """Charger le jeu de données et renvoyer le DataFrame brut."""
    df = pd.read_excel(path)
    return df


def describe_data(df):
    """Afficher les statistiques descriptives et le compte des valeurs manquantes."""
    print(df.describe())
    print("\nValeurs manquantes par colonne :\n", df.isnull().sum())


def standardize(df):
    """Centrer-réduire les variables et renvoyer l'échelle ajustée et la matrice."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df)
    return scaler, x_scaled


def select_k(x_scaled, k_candidates):
    """Évaluer l'inertie et la silhouette pour chaque K candidat."""
    inertias = []
    silhouettes = []
    for k in k_candidates:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(x_scaled)
        inertias.append(kmeans.inertia_)
        score = silhouette_score(x_scaled, labels)
        silhouettes.append(score)
        print(f"K = {k} -> Inertie : {kmeans.inertia_:.2f}, Silhouette : {score:.3f}")
    return inertias, silhouettes


def plot_selection(k_candidates, inertias, silhouettes):
    """Tracer la méthode du coude et le coefficient de silhouette."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].plot(k_candidates, inertias, marker="o", color="b")
    ax[0].set_title("Méthode du coude (Inertie)")
    ax[0].set_xlabel("Nombre de clusters (K)")
    ax[0].set_ylabel("Inertie intra-classe")
    ax[0].grid(True)

    ax[1].plot(k_candidates, silhouettes, marker="s", color="g")
    ax[1].set_title("Coefficient de Silhouette")
    ax[1].set_xlabel("Nombre de clusters (K)")
    ax[1].set_ylabel("Score de Silhouette moyen")
    ax[1].grid(True)

    plt.tight_layout()
    plt.show()


def fit_final(x_scaled, k_final):
    """Ajuster le modèle K-Means final et renvoyer le modèle et les étiquettes."""
    kmeans_final = KMeans(n_clusters=k_final, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans_final.fit_predict(x_scaled)
    return kmeans_final, labels


def plot_pca(x_scaled, kmeans_final, labels, k_final):
    """Projeter les groupes sur les deux premiers axes de l'ACP."""
    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x_scaled)
    centroids_pca = pca.transform(kmeans_final.cluster_centers_)

    plt.figure(figsize=(8, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i in range(k_final):
        plt.scatter(
            x_pca[labels == i, 0],
            x_pca[labels == i, 1],
            s=50,
            c=colors[i],
            label=f"Groupe {i}",
            alpha=0.8,
        )

    plt.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        s=200,
        c="red",
        marker="X",
        edgecolor="black",
        label="Centroïdes",
    )

    plt.title("Segmentation K-Means (K=3) projetée sur les 2 premiers axes PCA")
    plt.xlabel(
        f"Composante Principale 1 ({pca.explained_variance_ratio_[0] * 100:.1f}% de variance)"
    )
    plt.ylabel(
        f"Composante Principale 2 ({pca.explained_variance_ratio_[1] * 100:.1f}% de variance)"
    )
    plt.legend()
    plt.grid(True)
    plt.show()

    return pca


def interpret_centroids(scaler, kmeans_final, columns):
    """Reconvertir les centroïdes dans l'échelle d'origine et les afficher."""
    centroids_original = pd.DataFrame(
        scaler.inverse_transform(kmeans_final.cluster_centers_),
        columns=columns,
    )
    print(centroids_original.round(2))
    return centroids_original


def main():
    df = load_data(DATA_PATH)
    describe_data(df)

    scaler, x_scaled = standardize(df)
    df_scaled = pd.DataFrame(x_scaled, columns=df.columns)
    print("\nDonnées standardisées :\n", df_scaled.head())

    inertias, silhouettes = select_k(x_scaled, K_CANDIDATES)
    plot_selection(K_CANDIDATES, inertias, silhouettes)

    kmeans_final, labels = fit_final(x_scaled, K_FINAL)
    plot_pca(x_scaled, kmeans_final, labels, K_FINAL)

    interpret_centroids(scaler, kmeans_final, df.columns)


if __name__ == "__main__":
    main()