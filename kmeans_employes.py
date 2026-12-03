import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
n = 300
# --- Profils latents pour rendre les données réalistes ---
deps = ["IT", "RH", "Finance", "Marketing", "Production"]
latent = rng.choice(4, n, p=[0.3, 0.25, 0.25, 0.2])
dep_probs = {0:[.60,.02,.08,.05,.25], 1:[.05,.30,.30,.30,.05], 2:[.10,.15,.20,.25,.30], 3:[.15,.15,.30,.30,.10]}
dep = [rng.choice(deps, p=dep_probs[l]) for l in latent]
anc = np.clip(np.where(latent==2, rng.normal(14,4,n), np.where(latent==0, rng.normal(3,1.5,n), rng.normal(7,3,n))),0,35).round(1)
form = np.clip(np.where(latent==0, rng.normal(3.2,.7,n), np.where(latent==1, rng.normal(3.6,.8,n), rng.normal(2.4,.9,n))).round(),1,5)
def sk(m): return np.clip(rng.normal(m,1,n),1,10).round(1)
tech  = np.select([latent==0,latent==1,latent==2,latent==3],[sk(8),sk(5),sk(6),sk(4)])
comm  = np.select([latent==0,latent==1,latent==2,latent==3],[sk(5),sk(7),sk(6),sk(8)])
lead  = np.select([latent==0,latent==1,latent==2,latent==3],[sk(3),sk(8),sk(7),sk(4)])
df = pd.DataFrame(dict(id=range(1,n+1), service=dep, anciennete=anc, formation=form.astype(int),
                       competence_technique=tech, communication=comm, leadership=lead))
df.to_csv("/mnt/user-data/outputs/employes_fictifs.csv", index=False)

# --- Prétraitement ---
num = ["anciennete","formation","competence_technique","communication","leadership"]
X = pd.concat([df[num], pd.get_dummies(df["service"], prefix="srv").astype(float)], axis=1)
Xs = StandardScaler().fit_transform(X)

# --- Choix de k ---
print("k | inertie | silhouette")
res=[]
for k in range(2,9):
    km = KMeans(k, n_init=20, random_state=42).fit(Xs)
    s = silhouette_score(Xs, km.labels_); res.append((k,s))
    print(k, round(km.inertia_,1), round(s,3))
kbest = 5
km = KMeans(kbest, n_init=20, random_state=42).fit(Xs)
df["cluster"]=km.labels_

print("\nTaille:\n", df.cluster.value_counts().sort_index())
print("\nMoyennes:\n", df.groupby("cluster")[num].mean().round(2))
print("\nServices (%):\n", (pd.crosstab(df.cluster, df.service, normalize="index")*100).round(0))
df.to_csv("/mnt/user-data/outputs/employes_clusters.csv", index=False)
