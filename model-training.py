import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("Chargement et nettoyage final...")
df = pd.read_csv("data_for_ml.csv", low_memory=False)

# 1. Nettoyage strict du Code Département
df['Code departement'] = df['Code departement'].astype(str).str.zfill(2)

# 2. Création d'une variable 'Prix au m2 moyen par département'
# On utilise la moyenne par département, c'est plus stable que le code postal
dept_stats = df.groupby('Code departement')['Valeur fonciere'].mean()
df['Ref_Dept'] = df['Code departement'].map(dept_stats)

# 3. Sélection des variables
# On ajoute 'Surface reelle bati' au carré pour aider l'IA à voir les grands volumes
df['Surface_2'] = df['Surface reelle bati'] ** 2

features = ['Surface reelle bati', 'Surface_2', 'Nombre pieces principales', 'Type local_Maison', 'Ref_Dept']
X = df[features]
y = df['Valeur fonciere']

# 4. Entraînement plus "profond"
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Entraînement du Random Forest (Profondeur augmentée)...")
model = RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# 5. Score
y_pred = model.predict(X_test)
print(f"\n RÉSULTATS :")
print(f"Précision (R²) : {r2_score(y_test, y_pred):.2f}")
print(f"Erreur moyenne : {mean_absolute_error(y_test, y_pred):.0f} €")