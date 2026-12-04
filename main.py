"""
main.py : point d'entrée du pipeline (exécution via arguments CLI).

Exemples :
    python main.py --prepare --data Churn_Modelling.csv
    python main.py --train --data Churn_Modelling.csv
    python main.py --evaluate --data Churn_Modelling.csv
    python main.py --train --evaluate --data Churn_Modelling.csv   # enchaînement
    python main.py --predict 850 0 43 2 125510.82 1 1 1 79084.10
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Chemin du CSV")
    parser.add_argument("--model", default="classifier.joblib", help="Chemin du modèle")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle")
    parser.add_argument(
        "--predict",
        nargs=9,
        type=float,
        metavar="V",
        help=(
            "CreditScore Gender Age Tenure Balance "
            "NumOfProducts HasCrCard IsActiveMember EstimatedSalary"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.predict]):
        print("Aucune action demandée. Utilisez --help.")
        return

    if args.prepare or args.train or args.evaluate:
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        print(f"Train : {X_train.shape} | Test : {X_test.shape}")

    if args.train:
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    if args.evaluate:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)

    if args.predict:
        model = load_model(args.model)
        pred = predict(model, [args.predict])[0]
        print(
            "Prédiction :", "Le client part (1)" if pred == 1 else "Le client reste (0)"
        )


if __name__ == "__main__":
    main()
