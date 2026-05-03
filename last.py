# =========================================================
# ANEMIA PIPELINE
# Model 1: Binary Classification -> Anemic / Normal
# Model 2: Multi-class Classification -> Anemia Type
# =========================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


###########################################################
#  DOSYA OKUMA
###########################################################

import os

def load_datasets(binary_path="binary_anemia.csv", types_path="anemia_types.csv"):
    BASE_DIR = os.path.dirname(__file__)

    binary_path = os.path.join(BASE_DIR, binary_path)
    types_path = os.path.join(BASE_DIR, types_path)

    binary_df = pd.read_csv(binary_path)
    types_df = pd.read_csv(types_path)

    binary_df.columns = binary_df.columns.str.strip()
    types_df.columns = types_df.columns.str.strip()

    binary_df = binary_df.rename(columns={
        "S. No.": "S_No",
        "PLT /mm3": "PLT"
    })

    if "S_No" in binary_df.columns:
        binary_df = binary_df.drop("S_No", axis=1)

    return binary_df, types_df


#SÜTUN KONTROLLERİ

    # print("\n=== COLUMN CHECK ===")
    # print("Binary columns:", binary_df.columns.tolist())
    # print("Types columns:", types_df.columns.tolist())

    # binary_features = set(binary_df.drop(columns=["Anemia"]).columns)
    # types_features = set(types_df.drop(columns=["Diagnosis"]).columns)

    # print("\nCommon columns:", sorted(binary_features & types_features))
    # print("Only in binary:", sorted(binary_features - types_features))
    # print("Only in types:", sorted(types_features - binary_features))

    return binary_df, types_df


###########################################################
# 2. MODEL 1 -> BINARY CLASSIFICATION
###########################################################

# 1.modelin anlaması için sayısal  dönüşümler 
def prepare_binary_data(binary_df):
    X_binary = binary_df.drop("Anemia", axis=1).copy()
    y_binary = binary_df["Anemia"].copy()

    le_sex = LabelEncoder()
    X_binary["Sex"] = le_sex.fit_transform(X_binary["Sex"])

    le_target = LabelEncoder()
    y_binary = le_target.fit_transform(y_binary)

    print("Sex classes:", le_sex.classes_)
    print("Binary target classes:", le_target.classes_)

    return X_binary, y_binary, le_sex, le_target


# HGB DEĞERİ ÇOK ÖNEMLİ ONUNLA BERBAR ELLEMDEN EĞİTİYOZ
def train_binary_model_with_hgb(X_binary, y_binary):
    X_train, X_test, y_train, y_test = train_test_split(
        X_binary,
        y_binary,
        test_size=0.2,
        random_state=42,
        stratify=y_binary
    )

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return rf_model, X_train, X_test, y_train, y_test, y_pred


#HGB ÇOK ÖNEMLİ VERİ MODEL EZBERLEMESİN ACABA EZBERLEDİ Mİ DİYE HGBYİ ÇIKARIT BAKKIYORUZ METRİKLERE

def train_binary_model_without_hgb(X_binary, y_binary):
    X_binary_no_hgb = X_binary.drop("HGB", axis=1)

    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X_binary_no_hgb,
        y_binary,
        test_size=0.2,
        random_state=42,
        stratify=y_binary
    )

    rf_model2 = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf_model2.fit(X_train2, y_train2)
    y_pred2 = rf_model2.predict(X_test2)

    print("Accuracy (NO HGB):", accuracy_score(y_test2, y_pred2))
    print(confusion_matrix(y_test2, y_pred2))
    print(classification_report(y_test2, y_pred2))

    return rf_model2, X_train2, X_test2, y_train2, y_test2, y_pred2

#MODEL 1 İN HGBLİ VE HGBSİZ CONFUSİON MATRIXLERİ
def plot_binary_confusion_matrices(rf_model, X_test, y_test, rf_model2, X_test2, y_test2):
    ConfusionMatrixDisplay.from_estimator(rf_model, X_test, y_test)
    plt.title("Confusion Matrix (HGB ile)")
    plt.show()

    ConfusionMatrixDisplay.from_estimator(rf_model2, X_test2, y_test2)
    plt.title("Confusion Matrix (HGB olmadan)")
    plt.show()


# ---------------------------------------------------------
# 3. MODEL 2 -> ANEMIA TYPE CLASSIFICATION
# ---------------------------------------------------------

def prepare_types_data(types_df):
    print("\n" + "=" * 60)
    print("ORIGINAL DIAGNOSIS DAGILIMI")
    print("=" * 60)
    print(types_df["Diagnosis"].value_counts())

    
    types_df_filtered = types_df[types_df["Diagnosis"] != "Healthy"].copy()

    
    types_df_filtered["Diagnosis"] = types_df_filtered["Diagnosis"].replace({
        "Macrocytic anemia": "Other",
        "Leukemia with thrombocytopenia": "Other",
        "Other microcytic anemia": "Other"
    })

    print("\nClass merge sonrasi:")
    print(types_df_filtered["Diagnosis"].value_counts())

    X_types = types_df_filtered.drop("Diagnosis", axis=1).copy()
    y_types = types_df_filtered["Diagnosis"].copy()

    le_types = LabelEncoder()
    y_types = le_types.fit_transform(y_types)

    X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
        X_types,
        y_types,
        test_size=0.2,
        random_state=42,
        stratify=y_types
    )

    return X_train_t, X_test_t, y_train_t, y_test_t, le_types, types_df_filtered, X_types.columns.tolist()

####MODEL 2 İÇN 5 FARKLI MODEL EĞİTİLTO KARŞILAŞTIRILIYOR 
def train_types_models(X_train_t, X_test_t, y_train_t, y_test_t, le_types):
    results_table = []

    # Random Forest
    rf_model_t = RandomForestClassifier(n_estimators=150, random_state=42)
    rf_model_t.fit(X_train_t, y_train_t)
    y_pred_t = rf_model_t.predict(X_test_t)

    print("\n" + "=" * 60)
    print("MODEL 2 - RANDOM FOREST")
    print("=" * 60)
    print("Accuracy:", accuracy_score(y_test_t, y_pred_t))
    print(confusion_matrix(y_test_t, y_pred_t))
    print(classification_report(y_test_t, y_pred_t, target_names=le_types.classes_, zero_division=0))

    # MLP
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=42
    )
    mlp_model.fit(X_train_t, y_train_t)
    y_pred_mlp = mlp_model.predict(X_test_t)

    print("\n" + "=" * 60)
    print("MODEL 2 - MLP")
    print("=" * 60)
    print("MLP Accuracy:", accuracy_score(y_test_t, y_pred_mlp))
    print(confusion_matrix(y_test_t, y_pred_mlp))
    print(classification_report(y_test_t, y_pred_mlp, target_names=le_types.classes_, zero_division=0))

    # Logistic Regression
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    lr_model.fit(X_train_t, y_train_t)
    y_pred_lr = lr_model.predict(X_test_t)

    print("\n" + "=" * 60)
    print("MODEL 2 - LOGISTIC REGRESSION")
    print("=" * 60)
    print("Logistic Regression Accuracy:", accuracy_score(y_test_t, y_pred_lr))
    print(confusion_matrix(y_test_t, y_pred_lr))
    print(classification_report(y_test_t, y_pred_lr, target_names=le_types.classes_, zero_division=0))

    # SVM
    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])
    svm_model.fit(X_train_t, y_train_t)
    y_pred_svm = svm_model.predict(X_test_t)

    print("\n" + "=" * 60)
    print("MODEL 2 - SVM")
    print("=" * 60)
    print("SVM Accuracy:", accuracy_score(y_test_t, y_pred_svm))
    print(confusion_matrix(y_test_t, y_pred_svm))
    print(classification_report(y_test_t, y_pred_svm, target_names=le_types.classes_, zero_division=0))

    # Gradient Boosting
    gb_model = GradientBoostingClassifier()
    gb_model.fit(X_train_t, y_train_t)
    y_pred_gb = gb_model.predict(X_test_t)

    print("\n" + "=" * 60)
    print("MODEL 2 - GRADIENT BOOSTING")
    print("=" * 60)
    print("Gradient Boosting Accuracy:", accuracy_score(y_test_t, y_pred_gb))
    print(confusion_matrix(y_test_t, y_pred_gb))
    print(classification_report(y_test_t, y_pred_gb, target_names=le_types.classes_, zero_division=0))

    models_dict = {
        "Random Forest": rf_model_t,
        "Gradient Boosting": gb_model,
        "SVM": svm_model,
        "Logistic Regression": lr_model,
        "MLP": mlp_model
    }

    for name, model in models_dict.items():
        y_pred = model.predict(X_test_t)

        results_table.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test_t, y_pred),
            "Precision": precision_score(y_test_t, y_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_test_t, y_pred, average="macro", zero_division=0),
            "F1-score": f1_score(y_test_t, y_pred, average="macro", zero_division=0)
        })

    df_results = pd.DataFrame(results_table)
    print("\n" + "=" * 60)
    print("MODEL 2 - GENEL SONUC TABLOSU")
    print("=" * 60)
    print(df_results)

    return models_dict, df_results


def plot_model2_results(df_results):
    df_results.set_index("Model")[["Accuracy", "F1-score"]].plot(
        kind="bar",
        figsize=(8, 5)
    )
    plt.title("Model Comparison (Accuracy & F1-score)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 4. MODEL BAĞLAMA
# ---------------------------------------------------------

def predict_full_pipeline(
    sample_dict,
    rf_model_binary,
    type_model,
    le_sex,
    le_target,
    le_types,
    model1_features,
    model2_features
):
    sample_df = pd.DataFrame([sample_dict]).copy()

    # Sex encode sadece Model 1 için gerekli
    if "Sex" in sample_df.columns:
        sample_df["Sex"] = le_sex.transform(sample_df["Sex"])

    # Model 1 input
    sample_model1 = sample_df[model1_features]
    pred_binary = rf_model_binary.predict(sample_model1)[0]
    pred_binary_label = le_target.inverse_transform([pred_binary])[0]

    result = {
        "binary_prediction": pred_binary_label,
        "type_prediction": None
    }

    # Sadece anemikse Model 2
    if pred_binary_label == "Anemic":
        sample_model2 = sample_df[model2_features]
        pred_type = type_model.predict(sample_model2)[0]
        pred_type_label = le_types.inverse_transform([pred_type])[0]
        result["type_prediction"] = pred_type_label

    return result


# ---------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------

def main():
    binary_df, types_df = load_datasets()

    # ===== MODEL 1 =====
    X_binary, y_binary, le_sex, le_target = prepare_binary_data(binary_df)

    rf_model, X_train, X_test, y_train, y_test, y_pred = train_binary_model_with_hgb(
        X_binary, y_binary
    )

    rf_model2, X_train2, X_test2, y_train2, y_test2, y_pred2 = train_binary_model_without_hgb(
        X_binary, y_binary
    )

    plot_binary_confusion_matrices(
        rf_model, X_test, y_test,
        rf_model2, X_test2, y_test2
    )

    # ===== MODEL 2 =====
    X_train_t, X_test_t, y_train_t, y_test_t, le_types, types_df_filtered, model2_features = prepare_types_data(types_df)

    models_dict, df_results = train_types_models(
        X_train_t, X_test_t, y_train_t, y_test_t, le_types
    )

    plot_model2_results(df_results)

    # İstersen burada final model olarak Gradient Boosting seç
    best_type_model = models_dict["Gradient Boosting"]

    model1_features = X_binary.columns.tolist()

    print("\n" + "=" * 60)
    print("CONNECTED PIPELINE TEST")
    print("=" * 60)

    # Kullanıcıdan birleşik olarak alınacak örnek veri
    sample_patient = {
        # Model 1 için gerekli
        "Age": 25,
        "Sex": "Female",
        "RBC": 3.97,
        "PCV": 30.5,
        "MCV": 77.0,
        "MCH": 22.6,
        "MCHC": 29.5,
        "RDW": 14.0,
        "TLC": 7.2,
        "PLT": 148,
        "HGB": 9.0,

        # Model 2 için gerekli ek veriler
        "WBC": 7.2,
        "LYMp": 30.7,
        "NEUTp": 60.7,
        "LYMn": 2.2,
        "NEUTn": 4.4,
        "HCT": 30.5,
        "PDW": 14.3,
        "PCT": 0.14
    }

    pipeline_result = predict_full_pipeline(
        sample_dict=sample_patient,
        rf_model_binary=rf_model,
        type_model=best_type_model,
        le_sex=le_sex,
        le_target=le_target,
        le_types=le_types,
        model1_features=model1_features,
        model2_features=model2_features
    )

    print(pipeline_result)


if __name__ == "__main__":
    main()