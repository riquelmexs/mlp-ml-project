import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

RANDOM_STATE = 42

def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=400,
            random_state=RANDOM_STATE,
            early_stopping=True,
            n_iter_no_change=15
        ))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = {
        "mlp__hidden_layer_sizes": [(32,), (64,)],
        "mlp__alpha": [1e-4, 1e-3],
        "mlp__learning_rate_init": [1e-3, 3e-3],
    }

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
        verbose=0
    )
    gs.fit(X_train, y_train)

    print("Melhores parâmetros:", gs.best_params_)
    print(f"Melhor média de CV (accuracy): {gs.best_score_:.4f}")

    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\nMatriz de confusão (teste):\n", confusion_matrix(y_test, y_pred))
    print("\nRelatório de classificação (teste):\n",
          classification_report(y_test, y_pred, target_names=data.target_names))
    print("ROC AUC (teste):", roc_auc_score(y_test, y_prob))

    out_path = "models/mlp_pipeline.joblib"
    joblib.dump(best_model, out_path)
    print(f"\nModelo salvo em: {out_path}")

if __name__ == "__main__":
    main()
