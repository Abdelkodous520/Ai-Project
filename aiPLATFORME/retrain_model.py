import pandas as pd 
import numpy as np 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Charger et préparer les données
df = pd.read_csv('dataset_vehicules_classification_100k.csv')
hauteur_mean = df['Hauteur_m'].mean()
roues_mode = df['Nombre_de_roues'].mode().iloc[0]
df['Hauteur_m'] = df['Hauteur_m'].fillna(hauteur_mean)
df['Nombre_de_roues'] = df['Nombre_de_roues'].fillna(roues_mode)

# Préparer X et y
X = df[['Hauteur_m', 'Nombre_de_roues']]  # Uniquement les deux features dont nous avons besoin
y = df['Type_de_vehicule'].map({'Camion': 0, 'Touristique': 1})

# Split et standardisation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Entraîner et sauvegarder le modèle
clf = LogisticRegression(random_state=42)
clf.fit(X_train_scaled, y_train)

# Sauvegarder le modèle ET le scaler
joblib.dump(clf, 'logistic_regression_sklearn.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Test rapide
test_data = np.array([[2.0, 4.0], [4.0, 10.0]])  # [petit véhicule, grand véhicule]
test_scaled = scaler.transform(test_data)
predictions = clf.predict(test_scaled)
print("\nTest de prédiction:")
print("Petit véhicule (2m, 4 roues):", "Touristique" if predictions[0] == 1 else "Camion")
print("Grand véhicule (4m, 10 roues):", "Touristique" if predictions[1] == 1 else "Camion")