#  Analyse Prédictive Immobilière (DVF France)

Ce projet utilise le Machine Learning pour prédire le prix des biens immobiliers en France à partir des données "Demandes de Valeurs Foncières".

##  Performances du Modèle
- **Algorithme** : Random Forest Regressor
- **Précision (R²)** : 0.37
- **Erreur Moyenne (MAE)** : ~109 000 €

## Feature Engineering
- Nettoyage des données DVF (virgules, espaces, types).
- Target Encoding par département pour capturer la dimension géographique.
- Variables polynomiales sur la surface.

##  Installation
1. `python -m venv venv`
2. `source venv/bin/activate` (ou `.\venv\Scripts\activate`)
3. `pip install pandas scikit-learn`