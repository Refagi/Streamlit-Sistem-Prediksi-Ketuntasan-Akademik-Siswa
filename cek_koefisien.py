import joblib
import pandas as pd

# 1. Muat artefak model terbaik hasil training
artifact = joblib.load("best_student_model.joblib")
pipeline = artifact["pipeline"]

# 2. Ambil tahap preprocessor dan classifier (SVM) dari dalam pipeline
preprocessor = pipeline.named_steps["preprocessor"]
svm_model = pipeline.named_steps["classifier"]

# 3. Ambil seluruh nama fitur (40 kolom setelah One-Hot Encoding)
feature_names = preprocessor.get_feature_names_out()

# 4. Ambil nilai bobot koefisien dari atribut .coef_ milik SVM linear
coefficients = svm_model.coef_[0]

# 5. Gabungkan ke dalam tabel dan urutkan dari pengaruh terbesar
df_coef = pd.DataFrame({
    "Nama_Fitur_Pipeline": feature_names,
    "Koefisien": coefficients,
    "Abs_Koefisien": abs(coefficients)
}).sort_values(by="Abs_Koefisien", ascending=False)

# Rapikan nama kolom (hilangkan awalan 'num__' dan 'cat__')
df_coef["Nama_Fitur_Pipeline"] = (
    df_coef["Nama_Fitur_Pipeline"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

# Tampilkan 15 fitur dengan pengaruh paling besar
print("=== TOP 15 KOEFISIEN FITUR MODEL SVM LINEAR ===")
print(df_coef[["Nama_Fitur_Pipeline", "Koefisien"]].head(15).to_string(index=False))