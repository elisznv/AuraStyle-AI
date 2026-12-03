import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Морфометрични характеристики (5 нормализирани съотношения):
# 1. face_len / cheek_w   (съотношение височина към ширина при скулите)
# 2. forehead_w / cheek_w (ширина на челото спрямо скулите)
# 3. jaw_w / cheek_w      (ширина на челюстта спрямо скулите)
# 4. jaw_w / forehead_w   (съотношение челюст към чело)
# 5. chin_taper           (заостреност на долната третина на лицето)
PROTOTYPES = {
    "овално":     [1.42, 0.88, 0.76, 0.86, 0.68],
    "кръгло":     [1.12, 0.86, 0.82, 0.95, 0.78],
    "квадратно":  [1.16, 0.96, 0.95, 0.99, 0.86],
    "сърцевидно": [1.35, 0.98, 0.68, 0.69, 0.58],
    "диамантено": [1.40, 0.78, 0.70, 0.90, 0.62],
    "издължено":  [1.62, 0.88, 0.80, 0.91, 0.72],
}


def train_and_save(
    model_path: str = "face_shape_model.joblib",
    metrics_path: str = "model_metrics.json",
):
    np.random.seed(42)
    X, y = [], []

    # Генериране на балансиран набор от данни (по 400 примера на клас = 2400 общо)
    for label, base_ratios in PROTOTYPES.items():
        for _ in range(400):
            noise = np.random.normal(0, 0.032, size=len(base_ratios))
            X.append(np.array(base_ratios) + noise)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=4,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = round(float(accuracy_score(y_test, y_pred)) * 100, 2)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=list(PROTOTYPES.keys())).tolist()

    metrics_data = {
        "algorithm": "Random Forest Classifier (200 trees, max_depth=10)",
        "features_count": 5,
        "dataset_size": len(X),
        "test_size": len(X_test),
        "accuracy_percent": acc,
        "macro_f1": round(float(report["macro avg"]["f1-score"]) * 100, 2),
        "classes": list(PROTOTYPES.keys()),
        "confusion_matrix": cm,
        "per_class_f1": {
            cls: round(float(report[cls]["f1-score"]) * 100, 2)
            for cls in PROTOTYPES.keys()
        },
    }

    joblib.dump(clf, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, ensure_ascii=False, indent=2)

    print(f"Моделът е обучен успешно! Точност (Accuracy): {acc}%, Macro F1: {metrics_data['macro_f1']}%")
    return clf, metrics_data


if __name__ == "__main__":
    train_and_save()
