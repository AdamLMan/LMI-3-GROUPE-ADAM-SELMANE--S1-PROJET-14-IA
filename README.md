# LMI-3-S1-PROJET-14-IA
LMI 3 S1 PROJET 14 IA 

# Segmentation d'employés par K-Means

Projet de démonstration de **clustering non supervisé** (K-Means) sur un jeu de données **fictif** d'employés : génération des données, prétraitement, choix du nombre de clusters et profilage des groupes obtenus.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `kmeans_employes.py` | Script principal : génère les données, entraîne le K-Means et affiche les statistiques par cluster |
| `employes_fictifs.csv` | Jeu de données synthétique (300 employés) produit par le script |
| `employes_clusters.csv` | Même jeu de données avec une colonne `cluster` supplémentaire (résultat du K-Means) |

## Description des données

Les données sont générées aléatoirement (graine `42`, donc reproductibles) à partir de **4 profils latents** (par ex. profil très technique et junior, profil communicant/leader, profil senior…) qui rendent les données plus réalistes et donnent une structure à retrouver.

| Colonne | Type | Description |
|---|---|---|
| `id` | entier | Identifiant de l'employé (1 à 300) |
| `service` | catégorielle | `IT`, `RH`, `Finance`, `Marketing` ou `Production` |
| `anciennete` | numérique | Ancienneté en années (0 à 35) |
| `formation` | ordinale | Niveau de formation de 1 à 5 |
| `competence_technique` | numérique | Score de 1 à 10 |
| `communication` | numérique | Score de 1 à 10 |
| `leadership` | numérique | Score de 1 à 10 |
| `cluster` | entier | Cluster attribué (uniquement dans `employes_clusters.csv`) |

> ⚠️ Toutes les données sont fictives et ne représentent aucune personne réelle.

## Méthodologie

1. **Génération des données** : chaque employé reçoit un profil latent qui influence son service, son ancienneté, sa formation et ses scores de compétences.
2. **Prétraitement** :
   - encodage *one-hot* de la variable `service` ;
   - standardisation de toutes les variables avec `StandardScaler` (moyenne 0, écart-type 1), indispensable pour K-Means qui repose sur des distances.
3. **Choix de k** : pour `k` de 2 à 8, le script calcule l'**inertie** (méthode du coude) et le **score de silhouette**.
4. **Entraînement final** : K-Means avec `k = 5` (`n_init=20`, `random_state=42`).
5. **Interprétation** : affichage de la taille de chaque cluster, des moyennes des variables numériques par cluster et de la répartition des services (en %).




## Personnalisation

- **Nombre d'employés** : modifier `n = 300`.
- **Nombre de clusters** : modifier `kbest = 5` (à choisir selon les courbes d'inertie et de silhouette affichées).
- **Reproductibilité** : changer la graine `default_rng(42)` pour générer un autre jeu de données.
- **Variables utilisées** : adapter la liste `num` ou retirer l'encodage de `service` pour un clustering uniquement basé sur les compétences.

## Pistes d'amélioration

- Visualiser les clusters en 2D avec l'ACP (`PCA` est déjà importé dans le script mais pas encore utilisé).
- Tracer les courbes d'inertie et de silhouette avec `matplotlib`.
- Comparer avec d'autres algorithmes (clustering hiérarchique, GMM, DBSCAN).
- Mesurer la stabilité des clusters selon la graine aléatoire.
