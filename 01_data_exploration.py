# étape 1 : comprendre le problème et préparer les données
# problème de regression (supervisé) car la cible est une valeur numérique et les données sont etiquetées
# le modèle doit prédire le retard en minutes à travers les caratéristiques du vol 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. charger le dataset 
df = pd.read_csv("data/Train.csv")

# 2. examiner les colonnes 
print("Dimensions :", df.shape) #dimensions du dataset (nb_rows; nb_cols)

print("************************info**********************")
df.info() #noms et types de colonnes

print("************************aperçu**********************")
print(df.head()) #aperçu des premières lignes

print("************************colonnes**********************")
print(df.columns.to_list()) 

print("************************describe**********************")
print(df.describe(include="all").T) #statistiques descriptives

print("************************vals manquantes**********************")
print(df.isnull().sum()) #nombre de valeurs manquantes par colonne

print("************************lignes dupliquées**********************")
print("Doublons :", df.duplicated().sum())

# EDA : exploratory data analysis
# convertir les colonnes temp en dates pour faciliter l'analyse
print(df[["DATOP", "STD", "STA"]].head(10).to_string(index=False))

print("\nFormats bruts :")
for col in ["DATOP", "STD", "STA"]:
    print(f"\n{col}")
    print(df[col].dropna().astype(str).head(5).tolist())
    
#date d'opération du vol
df["DATOP"] = pd.to_datetime(df["DATOP"], errors="coerce") #coerce pour les val invalides devient Nat au lieu de bloquer le code

#heure de départ prévue
df["STD"] = pd.to_datetime(df["STD"], errors="coerce")

#heure d'arrivee prévue 2016-03-08 01.00.00 (il faut verifier que c'est le m format pour tt)
df["STA"] = pd.to_datetime(df["STA"], format="%Y-%m-%d %H.%M.%S", errors="coerce")

#verifier combien de dates non pas pu etre interprétées
print("************************dates non interpretees**********************")
print(df[["DATOP", "STD", "STA"]].isna().sum()) 


# analyser la distribution de la variable cible (retard en minutes)

#histogramme 
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="target", bins=50)
plt.title("Distribution du retard en minutes")
plt.xlabel("Retard (minutes)")
plt.ylabel("Nombre de vol")
plt.show()

# retards courants (<= 180)
plt.figure(figsize=(10, 5))
sns.histplot(data=df[df["target"].between(0, 180)], x="target", bins=40)
plt.title("Distribution des retards jusqu'a 180 minutes")
plt.xlabel("Retard (minutes)")
plt.ylabel("Nombre de vol")
plt.tight_layout()
plt.show()

#boxplot pour détecter les valeurs extremes (il affiche la mediane, les quartiles et les outliers)
plt.figure(figsize=(10, 3))
sns.boxplot(x=df["target"])
plt.title("Boxplot des retards")
plt.xlabel("retard")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 3))
sns.boxplot(x=df.loc[df["target"].between(0, 180), "target"])
plt.title("Boxplot des retards jusqu'a 180 minutes")
plt.xlabel("retard")
plt.tight_layout()
plt.show()

# analyse des var catégorielles
# répartition de STATUS : ATA, DEL, SCH, DEP, RTR -> quelles catégories sont les plus fréquentes ?
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="STATUS", order=df["STATUS"].value_counts().index) # histogram across a categorical, instead of quantitative, variable : compter le nb d'apparitions de chaque catégorie
plt.title("Nombre de vols par statut")
plt.xlabel("Statut")
plt.ylabel("Nombre de vols")
plt.tight_layout() #ajuste auto l'espacement entre et autour des sous-graphiques(subplots) pour eviter le chevauchement
plt.show()

# relation de STATUT avec la valeur cible
print("relation entre STATUT et la valeur cible:")
print(df.groupby("STATUS")["target"].agg(["count", "mean", "median", "min", "max"]).sort_values("count", ascending=False))

# aeroport de départ (les 15 aéroports les plus fréquents)
top_airports = df["DEPSTN"].value_counts().head(15)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_airports.values, y=top_airports.index) # val num centrale (gen moy) pour  chaque catégorie d'une var
plt.title("15 aéroports les plus fréquents de départ")
plt.xlabel("Nombre de vols")
plt.ylabel("Aéroport")
plt.tight_layout()
plt.show()

# aeroport d'arrivée' (les 15 aéroports les plus fréquents)
top_airports_arrv = df["ARRSTN"].value_counts().head(15)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_airports_arrv.values, y=top_airports_arrv.index)
plt.title("15 aéroports les plus fréquents d'arrivée")
plt.xlabel("Nombre de vols")
plt.ylabel("Aéroport")
plt.tight_layout()
plt.show()

# feature engineering
# étudier les retards selon le temps (jour, mois ou l'heure) on va créer de new colonnes à partir de STD
df["departure_hour"]= df["STD"].dt.hour
df["departure_month"]= df["STD"].dt.month
df["departure_dayofweek"]= df["STD"].dt.dayofweek # 0 pour lundi -> 6 pour dimanche 

# retard selon l'heure de départ
hourly_delay = df.groupby("departure_hour")["target"].median()
plt.figure(figsize=(10, 5))
sns.lineplot(x=hourly_delay.index, y=hourly_delay.values, marker="o") #graphique lin (courbe) evolution d'une var num ./. a une autre, "o" pour ajouter les pts
plt.title("Retard médian selon l'heure de départ")
plt.xlabel("heure prévue de départ")
plt.ylabel("retard médian")
plt.xticks(range(24)) # afficher 24 graduations sur l’axe horizontal (X), de 0 à 23
plt.tight_layout()
plt.show()

#retard selon le mois
monthly_delay= df.groupby("departure_month")["target"].median()
plt.figure(figsize=(10, 5))
sns.barplot(x=monthly_delay.index, y=monthly_delay.values)
plt.title("retard médian selon le mois de départ")
plt.xlabel("mois")
plt.ylabel("retard médian")
plt.xticks(range(1,13))
plt.tight_layout()
plt.show()

# Retard médian selon le jour de la semaine
weekday_delay = df.groupby(
    "departure_dayofweek"
)["target"].median()

plt.figure(figsize=(9, 5))
sns.barplot(x=weekday_delay.index, y=weekday_delay.values)
plt.title("Retard médian selon le jour de la semaine")
plt.xlabel("Jour (0 = lundi, 6 = dimanche)")
plt.ylabel("Retard médian (minutes)")
plt.xticks(range(7))
plt.tight_layout()
plt.show()

# Retard médian selon les routes les plus fréquentes
df["route"] = df["DEPSTN"] + " → " + df["ARRSTN"]

top_routes = df["route"].value_counts().head(10).index
route_delay = (
    df[df["route"].isin(top_routes)]
    .groupby("route")["target"]
    .median()
    .sort_values()
)

plt.figure(figsize=(10, 6))
sns.barplot(x=route_delay.values, y=route_delay.index)
plt.title("Retard médian des 10 routes les plus fréquentes")
plt.xlabel("Retard médian (minutes)")
plt.ylabel("Route")
plt.tight_layout()
plt.show()


# etudier les corrélations (corrélation : mesure la force et le sens d'une relation entre deux var num)
# dans notre cas elle est peu informatif car la plus part des var sont catégorielles sauf target et id
# numeric_df = df.select_dtypes(include="number")
# corr=numeric_df.corr(method="pearson")
# plt.figure(figsize=(10, 7))
# sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0)
# plt.title("matrice de corrélation")
# plt.tight_layout()
# plt.show()


# date de vol prévue 
df["scheduled_duration_min"]= (df["STA"]-df["STD"]).dt.total_seconds() / 60
print(df[["DATOP", "STD", "STA", "scheduled_duration_min"]].head(20))

print("Durées manquantes :",
      df["scheduled_duration_min"].isna().sum())

print("Durées négatives :",
      (df["scheduled_duration_min"] < 0).sum())

print("Durées nulles :",
      (df["scheduled_duration_min"] == 0).sum())

print(df["scheduled_duration_min"].describe())

print(
    df.loc[
        df["scheduled_duration_min"] <= 0,
        ["DATOP", "STD", "STA", "scheduled_duration_min"]
    ].head(20)
)

# comprendre les vals de target 
print("Statistiques de target :")
print(df["target"].describe())

print("\nNombre de vols sans retard :",
      (df["target"] == 0).sum())

print("\nNombre de vols avec retard positif :",
      (df["target"] > 0).sum())

print("\nNombre de retards supérieurs à 180 min :",
      (df["target"] > 180).sum())

print("\nLes 10 plus grands retards :")
print(df.nlargest(10, "target")[
    ["DATOP", "FLTID", "DEPSTN", "ARRSTN", "STATUS", "target"]
])

# Examiner les durées les plus longues
print(
    df.nlargest(20, "scheduled_duration_min")[
        [
            "DATOP",
            "FLTID",
            "DEPSTN",
            "ARRSTN",
            "STD",
            "STA",
            "scheduled_duration_min"
        ]
    ].to_string(index=False)
)

print("Durées > 6 h :",
      (df["scheduled_duration_min"] > 360).sum())

print("Durées > 12 h :",
      (df["scheduled_duration_min"] > 720).sum())

print("Durées > 24 h :",
      (df["scheduled_duration_min"] > 1440).sum())

# 1. Les durées prévues les plus longues
print("=== 20 durées les plus longues ===")

print(
    df.nlargest(20, "scheduled_duration_min")[
        ["DATOP", "FLTID", "STD", "STA",
         "scheduled_duration_min", "target"]
    ].to_string(index=False)
)

# 2. Nombre de durées suspectes
print("\n=== Durées anormalement longues ===")

for seuil in [360, 720, 1440]:
    nb = (df["scheduled_duration_min"] > seuil).sum()
    print(f"> {seuil} minutes : {nb} vols")

# 3. Répartition des retards extrêmes
print("\n=== Retards par tranche ===")

bins = [-1, 0, 15, 60, 180, float("inf")]
labels = [
    "0 min",
    "1-15 min",
    "16-60 min",
    "61-180 min",
    "> 180 min"
]

print(
    pd.cut(df["target"], bins=bins, labels=labels)
      .value_counts(sort=False)
)

# Identifier les durées suspectes
suspectes = df[df["scheduled_duration_min"] > 720].copy()

print("Nombre de durées > 12 h :", len(suspectes))

print("\nRépartition des statuts :")
print(suspectes["STATUS"].value_counts())

print("\nIdentifiants de vols les plus fréquents :")
print(suspectes["FLTID"].value_counts().head(20))

print("\nDépart et arrivée identiques :")
print((suspectes["DEPSTN"] == suspectes["ARRSTN"]).sum())

print("\nStatistiques de target pour ces lignes :")
print(suspectes["target"].describe())

# vérifier les codes de vols qui se termient pas 0000
masque_0000 = df["FLTID"].str.endswith("0000")

print("Vols dont FLTID se termine par 0000 :",
      masque_0000.sum())

print(
    df.loc[
        masque_0000,
        ["FLTID", "DEPSTN", "ARRSTN",
         "STATUS", "target", "scheduled_duration_min"]
    ].head(20).to_string(index=False)
)
