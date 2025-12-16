import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration de l'affichage pour les graphiques
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100
pd.set_option('display.max_columns', None)

# --- 1. TÉLÉCHARGEMENT ET COMPRÉHENSION DES DONNÉES (Étape 1) ---

print("--- 1. TÉLÉCHARGEMENT ET COMPRÉHENSION DES DONNÉES ---")

try:
    # Lecture du fichier d'entraînement (simule le téléchargement)
    # ASSUMPTION: 'doc/titanic3.xls' est dans le même dossier que ce script.
    df = pd.read_excel('doc/titanic3.xls', engine='xlrd')
    print("Fichier 'doc/titanic3.xls' chargé avec succès.")
except FileNotFoundError:
    print("ERREUR : Fichier 'doc/titanic3.xls' non trouvé.")
    print("Veuillez télécharger les données du Titanic depuis Kaggle et placer 'doc/titanic3.xls' dans le même répertoire.")
    exit()

print("\n--- Aperçu des 5 premières lignes ---")
print(df.head())

print("\n--- Information générales sur les colonnes (types de données et valeurs manquantes) ---")
df.info()

print("\n--- Statistiques descriptives pour les colonnes numériques ---")
print(df.describe())

# Interprétation des colonnes:
# - Survived (0=Non, 1=Oui): Variable cible
# - Pclass (1, 2, 3): Classe du passager (indicateur socio-économique)
# - SibSp: Nombre de frères, sœurs/époux, épouses à bord
# - Parch: Nombre de parents/enfants à bord
# - Ticket: Numéro de billet (hétérogène, potentiellement non pertinent tel quel)
# - Fare: Tarif payé
# - Cabin: Numéro de cabine (beaucoup de valeurs manquantes)
# - Embarked (C, Q, S): Port d'embarquement

# --- 2. NETTOYAGE DES DONNÉES (Étape 2) ---

print("\n--- 2. NETTOYAGE DES DONNÉES ---")

# 2.1 Gérer les valeurs manquantes

# C’est la valeur qui sépare une série ordonnée en deux parties égales.
# Elle est moins sensible aux valeurs extrêmes (outliers) que la moyenne, ce qui explique pourquoi on l’utilise souvent pour l’imputation.
median_age = df['age'].median()
df['age'].fillna(median_age, inplace=True)
print(f"Valeurs manquantes dans 'age' remplacées par la médiane: {median_age}")

# 'embarked': Imputation par la mode (le port le plus fréquent)
mode_embarked = df['embarked'].mode()[0]
df['embarked'].fillna(mode_embarked, inplace=True)
print(f"Valeurs manquantes dans 'embarked' remplacées par la mode: {mode_embarked}")

# 'Cabin': Trop de valeurs manquantes (presque 77%) pour être imputées.
# Nous allons plutôt créer une nouvelle fonctionnalité (Cabin_Known) ou l'ignorer.
# Pour l'analyse exploratoire, nous allons simplement l'ignorer pour l'instant.

# 2.2 Création de nouvelles fonctionnalités utiles pour l'analyse

# 'FamilySize': Combinaison de SibSp et Parch + 1 (le passager lui-même)
df['family_size'] = df['sibsp'] + df['parch'] + 1
print("Nouvelle colonne 'family_size' créée.")

# 'IsAlone': Un indicateur pour les passagers voyageant seuls
df['is_alone'] = np.where(df['family_size'] == 1, 1, 0)
print("Nouvelle colonne 'is_alone' créée.")

# 2.3 Vérification post-nettoyage
print("\nVérification des valeurs manquantes après nettoyage:")
print(df.isnull().sum()) # Seule 'Cabin' devrait avoir des manquants

# --- 3. VISUALISATION ET PRÉSENTATION DES GRAPHIQUES (Étape 3) ---

print("\n--- 3. VISUALISATION ET PRÉSENTATION DES GRAPHIQUES ---")

# 3.1 Distribution de la variable cible (Survie)
plt.figure(figsize=(6, 5))
sns.countplot(x='survived', data=df, palette='viridis')
plt.title('Distribution des Passagers: Survie (0=Non, 1=Oui)')
plt.xlabel('Survie')
plt.ylabel('Nombre de Passagers')
plt.xticks([0, 1], ['Décédé (0)', 'A Survécu (1)'])
plt.show()

# Conclusion 3.1: Moins de personnes ont survécu que de personnes sont décédées.

# 3.2 Survie en fonction de la Classe (Pclass)
# Une des variables les plus critiques
plt.figure(figsize=(8, 6))
sns.countplot(x='pclass', hue='survived', data=df, palette='plasma')
plt.title('Survie par Classe de Passager (Pclass)')
plt.xlabel('Classe du Passager')
plt.ylabel('Nombre de Passagers')
plt.legend(title='Survie', labels=['Décédé', 'A Survécu'])
plt.xticks([0, 1, 2], ['1ère Classe', '2ème Classe', '3ème Classe'])
plt.show()

# Conclusion 3.2: Les passagers de 1ère classe avaient de bien meilleures chances de survie.
# Les passagers de 3ème classe sont les plus nombreux à ne pas avoir survécu.

# 3.3 Survie en fonction du Sexe (Sex)
plt.figure(figsize=(6, 5))
sns.countplot(x='sex', hue='survived', data=df, palette='coolwarm')
plt.title('Survie par Sexe')
plt.xlabel('Sexe')
plt.ylabel('Nombre de Passagers')
plt.legend(title='Survie', labels=['Décédé', 'A Survécu'])
plt.show()

# Conclusion 3.3: Le facteur "Femmes et Enfants d'abord" est clairement visible.
# Le taux de survie des femmes est beaucoup plus élevé que celui des hommes.

# 3.4 Survie en fonction de l'Âge (Distribution et Catégorisation)
# Utiliser une densité pour montrer la distribution
plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['survived'] == 0]['age'], label='Décédé', fill=True, color='red', alpha=0.5)
sns.kdeplot(df[df['survived'] == 1]['age'], label='A Survécu', fill=True, color='green', alpha=0.5)
plt.title('Distribution de l\'Âge pour les Survivants et les Décédés')
plt.xlabel('Âge')
plt.ylabel('Densité')
plt.legend()
plt.show()

# Conclusion 3.4: Les enfants (0-10 ans) ont un taux de survie élevé. 
# La majorité des décès se concentre dans la tranche d'âge des jeunes adultes (20-30 ans).

# 3.5 Survie en fonction de la Taille de la Famille (FamilySize)
plt.figure(figsize=(8, 6))
sns.countplot(x='family_size', hue='survived', data=df, palette='magma')
plt.title('Survie par Taille de Famille')
plt.xlabel('Taille de la Famille (SibSp + Parch + 1)')
plt.ylabel('Nombre de Passagers')
plt.legend(title='Survie', labels=['Décédé', 'A Survécu'])
plt.show()

# Conclusion 3.5: Les passagers voyageant seuls (FamilySize=1) sont les plus nombreux à périr.
# Les petites familles (taille 2 à 4) ont le meilleur taux de survie.
# Les très grandes familles (taille > 4) ont un faible taux de survie (probablement plus difficile de se rassembler).

# 3.6 Survie en fonction du Port d'Embarquement (Embarked)
plt.figure(figsize=(7, 5))
sns.countplot(x='embarked', hue='survived', data=df, palette='viridis')
plt.title('Survie par Port d\'Embarquement')
plt.xlabel('Port d\'Embarquement (C=Cherbourg, Q=Queenstown, S=Southampton)')
plt.ylabel('Nombre de Passagers')
plt.legend(title='Survie', labels=['Décédé', 'A Survécu'])
plt.show()

# Conclusion 3.6: Les passagers de Cherbourg (C) semblent avoir eu un meilleur taux de survie relatif.

print("\n--- ANALYSE TERMINÉE ---")
print("Les graphiques ci-dessus mettent en lumière l'importance des facteurs socio-économiques (Pclass), du genre (Sex) et de la taille de la famille (FamilySize) pour la survie sur le Titanic.")