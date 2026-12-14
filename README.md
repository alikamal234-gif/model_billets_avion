# Flight Price Predictor

Démo Streamlit d’estimation du prix d’un billet d’avion à partir des caractéristiques du vol. Le modèle est chargé avec joblib.

## Structure

- `app.py` : formulaire et prédiction.
- `notebooks/` : analyse exploratoire et expérimentation Random Forest.
- `models/` : modèle sérialisé.

## Démarrage

Exécute `python -m pip install -r requirements.txt`, puis `streamlit run app.py`. Les estimations ne sont pas des offres de réservation.
