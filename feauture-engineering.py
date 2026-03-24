import pandas as pd
import numpy as np

# 1. Chargement
print("Chargement des données...")
df = pd.read_csv("habitations_france_entiere.csv", low_memory=False)

# 2. NETTOYAGE RADICAL DES ESPACES ET VIRGULES
# On transforme en texte, on enlève les espaces, et on remplace la virgule par un point
for col in ['Valeur fonciere', 'Surface reelle bati']:
    df[col] = df[col].astype(str).str.strip().str.replace(',', '.')

# 3. CONVERSION NUMÉRIQUE
df['Valeur fonciere'] = pd.to_numeric(df['Valeur fonciere'], errors='coerce')
df['Surface reelle bati'] = pd.to_numeric(df['Surface reelle bati'], errors='coerce')

# On supprime les lignes vides après conversion
df = df.dropna(subset=['Valeur fonciere', 'Surface reelle bati'])

# 4. FILTRAGE ET VARIABLES (Ton Feature Engineering)
# On garde les prix entre 20 000 et 2 000 000 €
df = df[(df['Valeur fonciere'] > 20000) & (df['Valeur fonciere'] < 2000000)]
# On évite les surfaces à 0
df = df[df['Surface reelle bati'] > 5] 

if len(df) > 0:
    # Création de tes variables
    df['Prix_m2'] = df['Valeur fonciere'] / df['Surface reelle bati']
    
    # Encodage (Variable catégorielle -> numérique)
    df = pd.get_dummies(df, columns=['Type local'], drop_first=True)
    
    # Sauvegarde
    df.to_csv("data_for_ml.csv", index=False)
    print(f"SUCCÈS ! {len(df)} lignes prêtes dans 'data_for_ml.csv'")
else:
    print(" Toujours 0 lignes. Vérifie si le fichier source n'est pas vide !")
# Nettoyage des codes postaux
df['Code postal'] = df['Code postal'].astype(str).str.replace('.0', '', regex=False).str.zfill(5)
