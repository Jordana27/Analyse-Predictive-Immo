import pandas as pd

input_file = "valeursfoncieres-2024.txt" 
output_file = "habitations_france_entiere.csv"

print("Début du filtrage national... Cela peut prendre un peu plus de temps.")

# Lecture par morceaux pour gérer le gros volume de données
chunks = pd.read_csv(input_file, sep='|', low_memory=False, chunksize=100000, encoding='latin1')

df_list = []

for chunk in chunks:
    # Nettoyage des colonnes critiques
    chunk['Type local'] = chunk['Type local'].astype(str).str.strip()
    
    # On garde TOUTES les habitations de France
    mask = chunk['Type local'].str.upper().isin(['APPARTEMENT', 'MAISON'])
    
    # Sélection des colonnes utiles pour ton projet (Feature Engineering) [cite: 13]
    # Cela évitera que ton fichier final soit trop lourd
    cols_utiles = ['Valeur fonciere', 'Code departement', 'Code postal', 'Commune', 
                   'Nombre pieces principales', 'Surface reelle bati', 'Type local']
    
    df_list.append(chunk.loc[mask, cols_utiles])

# Fusion de tous les morceaux
df_final = pd.concat(df_list)

# Nettoyage final : suppression des lignes sans prix ou sans surface
df_final = df_final.dropna(subset=['Valeur fonciere', 'Surface reelle bati'])

# Sauvegarde
df_final.to_csv(output_file, index=False)

print(f"Terminé ! Ton fichier contient maintenant {len(df_final)} habitations.")
