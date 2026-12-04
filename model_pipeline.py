"""
model_pipeline.py
-----------------
Pipeline modulaire de prédiction du churn client (Churn_Modelling.csv).

Fonctions :
    prepare_data()   : charger, nettoyer, encoder et découper les données
    train_model()    : entraîner un RandomForestClassifier
    evaluate_model() : calculer accuracy, matrice de confusion, rapport
    save_model()     : sauvegarder le modèle avec joblib
    load_model()     : recharger un modèle sauvegardé
    predict()        : prédire à partir de nouveaux clients
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge et prétraite les données, puis les sépare en train/test.

    Étapes (issues du notebook) : lecture du CSV, contrôle des valeurs
    manquantes et doublons, encodage de 'Gender' (LabelEncoder),
    suppression des colonnes inutiles, split train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [
        c for c in COLUMNS_TO_DROP + FEATURE_COLUMNS + [TARGET] if c not in df.columns
    ]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

    print(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print(
        f"Valeurs manquantes : {int(df.isna().sum().sum())} | Doublons : {df.duplicated().any()}"
    )

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier.

    Args:
        X_train (DataFrame): variables explicatives d'entraînement.
        y_train (Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine aléatoire.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle sur le jeu de test.

    Args:
        model: modèle entraîné.
        X_test (DataFrame): variables explicatives de test.
        y_test (Series): cible de test.

    Returns:
        dict: {'accuracy', 'confusion_matrix', 'report'}
    """
    y_pred = model.predict(X_test)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"Accuracy score : {results['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :")
    print(results["confusion_matrix"])
    print(results["report"])
    return results


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier du modèle.

    Returns:
        Le modèle chargé.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model


def predict(model, features):
    """Prédit le churn pour un ou plusieurs clients.

    Args:
        model: modèle entraîné.
        features (list[list]): lignes de valeurs dans l'ordre FEATURE_COLUMNS.

    Returns:
        ndarray: prédictions (0 = reste, 1 = part).
    """
    return model.predict(pd.DataFrame(features, columns=FEATURE_COLUMNS))
