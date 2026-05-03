import streamlit as st
import pandas as pd
from last import (
    load_datasets,
    prepare_binary_data,
    train_binary_model_with_hgb,
    train_binary_model_without_hgb,
    prepare_types_data,
    train_types_models,
    predict_full_pipeline
)

st.title("Anemi Tespit Uygulaması")

# -------------------------------
# MODEL LOAD (CACHE)
# -------------------------------
@st.cache_resource
def load_models():
    binary_df, types_df = load_datasets()
    X_binary, y_binary, le_sex, le_target = prepare_binary_data(binary_df)
    
    # 1. HGB İLE MODEL EĞİTİMİ
    print("\n" + "=" * 60)
    print("MODEL 1 - HGB ILE")
    print("=" * 60)
    rf_model, _, _, _, _, _ = train_binary_model_with_hgb(X_binary, y_binary)
    
    # 2. HGB'SİZ MODEL EĞİTİMİ
    print("\n" + "=" * 60)
    print("MODEL 1 - HGB SIZ")
    print("=" * 60)
    rf_model_no_hgb, _, _, _, _, _ = train_binary_model_without_hgb(X_binary, y_binary)

    # Tip modelleri
    X_train_t, X_test_t, y_train_t, y_test_t, le_types, _, model2_features = prepare_types_data(types_df)
    models_dict, _ = train_types_models(X_train_t, X_test_t, y_train_t, y_test_t, le_types)
    best_type_model = models_dict["Gradient Boosting"]
    
    # Feature listelerini hazırla
    model1_features = X_binary.columns.tolist()
    model1_features_no_hgb = [c for c in model1_features if c != "HGB"]
    
    return rf_model, rf_model_no_hgb, best_type_model, le_sex, le_target, le_types, model1_features, model1_features_no_hgb, model2_features

# Modelleri tek seferde yüklüyoruz
rf_model, rf_model_no_hgb, best_type_model, le_sex, le_target, le_types, model1_features, model1_features_no_hgb, model2_features = load_models()


# TÜRKÇE ÇEVİRİ 

binary_labels_map = {
    "Anemic": "Anemik",
    "Normal": "Normal"
}

type_labels_map = {
    "Healthy": "Sağlıklı",
    "Normocytic hypochromic anemia": "Normositik Hipokromik Anemi",
    "Normocytic normochromic anemia": "Normositik Normokromik Anemi",
    "Iron deficiency anemia": "Demir Eksikliği Anemisi",
    "Thrombocytopenia": "Trombositopeni",
    "Other microcytic anemia": "Diğer Mikrositik Anemi",
    "Leukemia": "Lösemi",
    "Macrocytic anemia": "Makrositik Anemi",
    "Leukemia with thrombocytopenia": "Trombositopenili Lösemi"
}

# -------------------------------
# INPUT DEĞERLERİ
# -------------------------------
st.header("Hasta Bilgileri")

Age = st.number_input("Yaş", value=23)
Sex_input = st.selectbox("Cinsiyet", ["Kadın", "Erkek"])

RBC = st.number_input("RBC", value=4.98)
PCV = st.number_input("PCV", value=33.7)
MCV = st.number_input("MCV", value=67.6)
MCH = st.number_input("MCH", value=21.5)
MCHC = st.number_input("MCHC", value=31.8)
RDW = st.number_input("RDW", value=15.4)
TLC = st.number_input("TLC", value=5.35)
PLT = st.number_input("PLT", value=220)
HGB = st.number_input("HGB", value=10.7)

WBC = st.number_input("WBC", value=5.35)
LYMp = st.number_input("LYMp", value=31.1)
NEUTp = st.number_input("NEUTp", value=55.6)
LYMn = st.number_input("LYMn", value=1.66)
NEUTn = st.number_input("NEUTn", value=2.98)
HCT = st.number_input("HCT", value=33.7)
PDW = st.number_input("PDW", value=16.2)
PCT = st.number_input("PCT", value=0.282)



# # #Normocytic normochromic anemia
# RBC = st.number_input("RBC", key="RBC", value=3.5)
# PCV = st.number_input("PCV", key="PCV", value=30.0)
# MCV = st.number_input("MCV", key="MCV", value=90.0)
# MCH = st.number_input("MCH", key="MCH", value=30.0)
# MCHC = st.number_input("MCHC", key="MCHC", value=33.0)
# RDW = st.number_input("RDW", key="RDW", value=13.5)
# TLC = st.number_input("TLC", key="TLC", value=6.5)
# PLT = st.number_input("PLT", key="PLT", value=210)
# HGB = st.number_input("HGB", key="HGB", value=10.0)

# WBC = st.number_input("WBC", key="WBC", value=6.5)
# LYMp = st.number_input("LYMp", key="LYMp", value=32.0)
# NEUTp = st.number_input("NEUTp", key="NEUTp", value=58.0)
# LYMn = st.number_input("LYMn", key="LYMn", value=2.1)
# NEUTn = st.number_input("NEUTn", key="NEUTn", value=3.8)
# HCT = st.number_input("HCT", key="HCT", value=30.0)
# PDW = st.number_input("PDW", key="PDW", value=13.5)
# PCT = st.number_input("PCT", key="PCT", value=0.17)


# ###Normocytic hypochromic anemia
# RBC = st.number_input("RBC", key="RBC", value=2.77)
# PCV = st.number_input("PCV", key="PCV", value=24.2)
# MCV = st.number_input("MCV", key="MCV", value=87.7)
# MCH = st.number_input("MCH", key="MCH", value=26.3)
# MCHC = st.number_input("MCHC", key="MCHC", value=30.1)
# RDW = st.number_input("RDW", key="RDW", value=14.5)
# TLC = st.number_input("TLC", key="TLC", value=10.0)
# PLT = st.number_input("PLT", key="PLT", value=189)
# HGB = st.number_input("HGB", key="HGB", value=7.3)

# WBC = st.number_input("WBC", key="WBC", value=10.0)
# LYMp = st.number_input("LYMp", key="LYMp", value=43.2)
# NEUTp = st.number_input("NEUTp", key="NEUTp", value=50.1)
# LYMn = st.number_input("LYMn", key="LYMn", value=4.3)
# NEUTn = st.number_input("NEUTn", key="NEUTn", value=5.0)
# HCT = st.number_input("HCT", key="HCT", value=24.2)
# PDW = st.number_input("PDW", key="PDW", value=12.5)
# PCT = st.number_input("PCT", key="PCT", value=0.17)



# #lösemi   WBC çok yüksek (en kritik)   NEUT yüksek
# RBC = st.number_input("RBC", key="RBC", value=4.8)
# PCV = st.number_input("PCV", key="PCV", value=34.0)
# MCV = st.number_input("MCV", key="MCV", value=88.0)
# MCH = st.number_input("MCH", key="MCH", value=28.0)
# MCHC = st.number_input("MCHC", key="MCHC", value=32.0)
# RDW = st.number_input("RDW", key="RDW", value=13.0)
# TLC = st.number_input("TLC", key="TLC", value=12.0)
# PLT = st.number_input("PLT", key="PLT", value=140)
# HGB = st.number_input("HGB", key="HGB", value=10.5)

# WBC = st.number_input("WBC", key="WBC", value=15.0)
# LYMp = st.number_input("LYMp", key="LYMp", value=18.0)
# NEUTp = st.number_input("NEUTp", key="NEUTp", value=72.0)
# LYMn = st.number_input("LYMn", key="LYMn", value=2.7)
# NEUTn = st.number_input("NEUTn", key="NEUTn", value=10.5)
# HCT = st.number_input("HCT", key="HCT", value=34.0)
# PDW = st.number_input("PDW", key="PDW", value=15.5)
# PCT = st.number_input("PCT", key="PCT", value=0.21)




# -------------------------------
# PREDICT BUTTON
# -------------------------------
if st.button("Tahmin Et"):
    
    sex_mapping = {"Kadın": "Female", "Erkek": "Male"}
    Sex_mapped = sex_mapping[Sex_input]

    sample_patient = {
        "Age": Age,
        "Sex": Sex_mapped,
        "RBC": RBC, "PCV": PCV, "MCV": MCV, "MCH": MCH, "MCHC": MCHC,
        "RDW": RDW, "TLC": TLC, "PLT": PLT, "HGB": HGB, "WBC": WBC,
        "LYMp": LYMp, "NEUTp": NEUTp, "LYMn": LYMn, "NEUTn": NEUTn,
        "HCT": HCT, "PDW": PDW, "PCT": PCT
    }

    # -------------------------------
    # PIPELINE
    # -------------------------------
    result = predict_full_pipeline(
        sample_dict=sample_patient,
        rf_model_binary=rf_model,
        type_model=best_type_model,
        le_sex=le_sex,
        le_target=le_target,
        le_types=le_types,
        model1_features=model1_features,
        model2_features=model2_features
    )

    # -------------------------------
    # MODEL 1 SONUCU
    # -------------------------------
    sample_df = pd.DataFrame([sample_patient])
    sample_df["Sex"] = le_sex.transform(sample_df["Sex"])

    X_input = sample_df[model1_features]
    proba = rf_model.predict_proba(X_input)[0]

    max_idx = proba.argmax()
    confidence = round(proba[max_idx] * 100, 2)
    prediction_text = le_target.inverse_transform([0, 1])[max_idx]
    
    st.subheader("Sonuç")
    st.write("Anemi Tahmini:")
    st.success(f"%{confidence} {binary_labels_map.get(prediction_text, prediction_text)}")

    # -------------------------------
    # MODEL 2 SONUCU
    # -------------------------------
    if result["type_prediction"]:
        sample_df2 = pd.DataFrame([sample_patient])
        sample_df2["Sex"] = le_sex.transform(sample_df2["Sex"])

        X_input2 = sample_df2[model2_features]
        proba2 = best_type_model.predict_proba(X_input2)[0]

        type_idx = proba2.argmax()
        type_confidence = round(proba2[type_idx] * 100, 2)
        type_label = result["type_prediction"] 
        
        st.write("Anemi Türü:")
        st.warning(f"%{type_confidence} {type_labels_map.get(type_label, type_label)}")

    else:
        st.write("Anemi Türü:")
        st.success("Anemi Tespit Edilmedi")