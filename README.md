# Segmentation non supervisée du jeu de données Iris par K-Means et ACP

Démarche personnelle de familiarisation avec l'apprentissage non supervisé.
Ce projet a pour objectif de découvrir les méthodes d'apprentissage non
supervisé à partir d'un jeu de données botanique. Il ne cherche pas à prédire
une variable cible, mais à découvrir une structure de regroupement latente.
La démarche mobilise deux familles de techniques complémentaires :

- le partitionnement par K-Means, qui regroupe les observations en un nombre
  fixé de classes homogènes ;
- l'analyse en composantes principales (ACP), qui réduit la dimension des
  données à des fins de visualisation.

Le jeu retenu est celui d'Iris, un ensemble de référence en apprentissage
automatique. Chaque observation décrit une fleur par quatre mesures
morphométriques ; aucune étiquette d'espèce n'est fournie à l'algorithme.
La pertinence de la partition obtenue est donc évaluée a posteriori, par
confrontation aux groupes biologiques connus.

## 2. Données

Le fichier `Iris.xlsx` contient 150 observations et 4 variables quantitatives :

| Variable | Description |
|---|---|
| `sepal_length` | longueur du sépale, en centimètres |
| `sepal_width` | largeur du sépale, en centimètres |
| `petal_length` | longueur du pétale, en centimètres |
| `petal_width` | largeur du pétale, en centimètres |

Les 150 observations sont réparties en trois espèces de 50 individus chacune
(setosa, versicolor, virginica). Cette information n'est pas exploitée par le
modèle ; elle sert uniquement à l'interprétation finale. Le jeu ne comporte
aucune valeur manquante.

## 3. Méthodologie

### 3.1 Inspection et statistiques descriptives

Le jeu est chargé avec `pandas`. On examine les statistiques de synthèse
(moyenne, écart-type, minimum, maximum) et l'absence de valeurs manquantes.
Cette étape vérifie la cohérence des échelles et la propreté des données.

### 3.2 Standardisation

K-Means repose sur des distances euclidiennes. Les quatre variables n'étant
pas exprimées dans la même unité de dispersion, une variable de plus grande
amplitude dominerait le calcul des distances. On applique donc une
standardisation (centrage-réduction) : chaque variable est ramenée à une
moyenne nulle et à un écart-type unitaire. Les quatre mesures contribuent
ainsi à parts égales à la partition.

### 3.3 Sélection du nombre de groupes

Le nombre de classes K n'étant pas connu a priori, deux critères sont
comparés sur l'intervalle K de 2 à 6 :

- l'inertie intra-classe, qui mesure la dispersion des points au sein des
  groupes et décroît mécaniquement avec K ; le « coude » de la courbe signale
  le nombre de groupes au-delà duquel le gain devient marginal ;
- le coefficient de silhouette, indicateur de cohésion et de séparation
  compris entre -1 et 1, qui se maximise pour une partition bien tranchée.

Le compromis entre les deux critères conduit à retenir K = 3.

### 3.4 Ajustement du modèle final

Le modèle K-Means est ajusté sur les données standardisées avec K = 3 et une
graine aléatoire fixée pour assurer la reproductibilité. Chaque observation
est affectée au centroïde le plus proche.

### 3.5 Projection par analyse en composantes principales

Les données étant de dimension 4, une ACP à deux composantes est calculée pour
obtenir une représentation plane. Les observations et les centroïdes y sont
projetés et colorés selon leur groupe. Les deux premiers axes expliquent plus
de 95 % de la variance totale, ce qui garantit la fidélité de la
visualisation.

### 3.6 Interprétation des centroïdes

Les centroïdes, exprimés dans l'espace standardisé, sont reconvertis dans
l'échelle d'origine en centimètres afin de décrire physiquement chaque groupe
et de les rapprocher des espèces de référence.

## 4. Résultats

Inertie et silhouette selon K :

| K | Inertie | Silhouette |
|---|---|---|
| 2 | 222,36 | 0,582 |
| 3 | 139,82 | 0,460 |
| 4 | 114,09 | 0,387 |
| 5 | 90,93 | 0,346 |
| 6 | 81,54 | 0,317 |

La silhouette est maximale à K = 2, ce qui traduit la séparation nette d'une
espèce (setosa) par rapport aux deux autres. L'inertie, elle, chute
fortement entre K = 2 et K = 3 puis plus lentement : le coude se situe à 3.
Le choix de K = 3 réconcilie le critère de dispersion et la structure
biologique attendue, qui compte trois espèces.

Centroïdes dans l'échelle d'origine (cm) :

| Groupe | sepal_length | sepal_width | petal_length | petal_width | Espèce probable |
|---|---|---|---|---|---|
| 0 | 5,01 | 3,43 | 1,46 | 0,25 | setosa |
| 1 | 5,80 | 2,67 | 4,37 | 1,41 | versicolor |
| 2 | 6,78 | 3,10 | 5,51 | 1,97 | virginica |

La partition retrouvée coïncide avec la classification botanique de référence.
Le groupe 0, isolé, correspond à setosa, reconnaissable à ses pétales très
courts. Les groupes 1 et 2, plus proches, séparent versicolor et virginica,
la seconde se distinguant par des pétales nettement plus longs et plus larges.

## 5. Contenu du dépôt

| Fichier | Description |
|---|---|
| `Unsupervised_Learning_Iris_KMeans_PCA.ipynb` | Notebook exécuté, présentant le code, les figures et les tableaux. |
| `unsupervised_iris_kmeans.py` | Version script du même pipeline, exécutable de bout en bout. |
| `Iris.xlsx` | Jeu de données source. |
| `README.md` | Présentation du projet. |

## 6. Exécution

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
python unsupervised_iris_kmeans.py
```

Le notebook s'exécute avec Jupyter :

```bash
jupyter nbconvert --to notebook --execute Unsupervised_Learning_Iris_KMeans_PCA.ipynb --inplace
```