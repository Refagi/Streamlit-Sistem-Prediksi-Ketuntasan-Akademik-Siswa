import joblib
import pandas as pd
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Ketuntasan Belajar Siswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# LOAD MODEL PIPELINE & DATA PENDUKUNG
# ==============================================================================
@st.cache_resource
def load_artifact():
    return joblib.load("best_student_model.joblib")

@st.cache_data
def load_comparison():
    try:
        return pd.read_csv("model_comparison.csv")
    except FileNotFoundError:
        return None

try:
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    model_name = artifact["model_name"]
    threshold_score = artifact["threshold_score"]
    num_cols = artifact["num_cols"]
    cat_cols = artifact["cat_cols"]
    feature_defaults = artifact["feature_defaults"]
    cat_unique_values = artifact["cat_unique_values"]
    num_ranges = artifact["num_ranges"]
except FileNotFoundError:
    st.error("File 'best_student_model.joblib' tidak ditemukan! Pastikan file berada satu folder dengan 'app.py'.")
    st.stop()

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🎓 Sistem Prediksi Ketuntasan Akademik Siswa")
st.markdown(
    f"Aplikasi *Machine Learning* untuk memprediksi potensi ketuntasan ujian siswa "
    f"(batas **Exam Score ≥ {threshold_score}**) menggunakan pipeline terbaik: **{model_name}**."
)
st.divider()

# ==============================================================================
# NAVIGASI TAB
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "🔮 Simulasi Prediksi Siswa",
    "📊 Komparasi & Evaluasi Model",
    "ℹ️ Informasi & Batas Penggunaan"
])

# ------------------------------------------------------------------------------
# TAB 1: PREDIKSI INTERAKTIF
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Masukkan Profil & Kebiasaan Belajar Siswa")
    st.caption("Atur parameter utama di bawah ini, lalu klik tombol **Prediksi Ketuntasan**.")

    with st.form("prediction_form"):
        # Kelompok 1: Faktor Akademik & Kebiasaan Utama (Numerik)
        st.markdown("#### 1. Kebiasaan Belajar & Riwayat Akademik")
        col1, col2, col3 = st.columns(3)

        with col1:
            hours_studied = st.slider(
                "Jam Belajar per Minggu (Hours Studied)",
                min_value=num_ranges["Hours_Studied"][0],
                max_value=num_ranges["Hours_Studied"][1],
                value=num_ranges["Hours_Studied"][2]
            )
            attendance = st.slider(
                "Persentase Kehadiran (Attendance %)",
                min_value=num_ranges["Attendance"][0],
                max_value=num_ranges["Attendance"][1],
                value=num_ranges["Attendance"][2]
            )

        with col2:
            previous_scores = st.slider(
                "Nilai Ujian Sebelumnya (Previous Scores)",
                min_value=num_ranges["Previous_Scores"][0],
                max_value=num_ranges["Previous_Scores"][1],
                value=num_ranges["Previous_Scores"][2]
            )
            tutoring_sessions = st.slider(
                "Sesi Bimbingan Tambahan / Bulan (Tutoring)",
                min_value=num_ranges["Tutoring_Sessions"][0],
                max_value=num_ranges["Tutoring_Sessions"][1],
                value=num_ranges["Tutoring_Sessions"][2]
            )

        with col3:
            sleep_hours = st.slider(
                "Jam Tidur per Malam (Sleep Hours)",
                min_value=num_ranges["Sleep_Hours"][0],
                max_value=num_ranges["Sleep_Hours"][1],
                value=num_ranges["Sleep_Hours"][2]
            )
            physical_activity = st.slider(
                "Aktivitas Fisik / Minggu (Jam)",
                min_value=num_ranges["Physical_Activity"][0],
                max_value=num_ranges["Physical_Activity"][1],
                value=num_ranges["Physical_Activity"][2]
            )

        st.markdown("#### 2. Lingkungan Belajar & Dukungan Sosial")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            parental_inv = st.selectbox(
                "Keterlibatan Orang Tua",
                options=cat_unique_values["Parental_Involvement"],
                index=cat_unique_values["Parental_Involvement"].index(feature_defaults["Parental_Involvement"])
            )
            access_res = st.selectbox(
                "Akses Sumber Belajar",
                options=cat_unique_values["Access_to_Resources"],
                index=cat_unique_values["Access_to_Resources"].index(feature_defaults["Access_to_Resources"])
            )
            motivation = st.selectbox(
                "Tingkat Motivasi",
                options=cat_unique_values["Motivation_Level"],
                index=cat_unique_values["Motivation_Level"].index(feature_defaults["Motivation_Level"])
            )

        with c2:
            teacher_qual = st.selectbox(
                "Kualitas Pengajar",
                options=cat_unique_values["Teacher_Quality"],
                index=cat_unique_values["Teacher_Quality"].index(feature_defaults["Teacher_Quality"])
            )
            peer_inf = st.selectbox(
                "Pengaruh Teman Sebaya",
                options=cat_unique_values["Peer_Influence"],
                index=cat_unique_values["Peer_Influence"].index(feature_defaults["Peer_Influence"])
            )
            extracurricular = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                options=cat_unique_values["Extracurricular_Activities"],
                index=cat_unique_values["Extracurricular_Activities"].index(feature_defaults["Extracurricular_Activities"])
            )

        with c3:
            internet = st.selectbox(
                "Akses Internet di Rumah",
                options=cat_unique_values["Internet_Access"],
                index=cat_unique_values["Internet_Access"].index(feature_defaults["Internet_Access"])
            )
            family_income = st.selectbox(
                "Pendapatan Keluarga",
                options=cat_unique_values["Family_Income"],
                index=cat_unique_values["Family_Income"].index(feature_defaults["Family_Income"])
            )
            parental_edu = st.selectbox(
                "Pendidikan Orang Tua",
                options=cat_unique_values["Parental_Education_Level"],
                index=cat_unique_values["Parental_Education_Level"].index(feature_defaults["Parental_Education_Level"])
            )

        with c4:
            school_type = st.selectbox(
                "Jenis Sekolah",
                options=cat_unique_values["School_Type"],
                index=cat_unique_values["School_Type"].index(feature_defaults["School_Type"])
            )
            learning_dis = st.selectbox(
                "Kesulitan Belajar Khusus",
                options=cat_unique_values["Learning_Disabilities"],
                index=cat_unique_values["Learning_Disabilities"].index(feature_defaults["Learning_Disabilities"])
            )
            distance = st.selectbox(
                "Jarak Rumah ke Sekolah",
                options=cat_unique_values["Distance_from_Home"],
                index=cat_unique_values["Distance_from_Home"].index(feature_defaults["Distance_from_Home"])
            )
            gender = st.selectbox(
                "Jenis Kelamin",
                options=cat_unique_values["Gender"],
                index=cat_unique_values["Gender"].index(feature_defaults["Gender"])
            )

        submitted = st.form_submit_button("🔍 Prediksi Ketuntasan Siswa", use_container_width=True, type="primary")

    if submitted:
        input_data = pd.DataFrame([{
            "Hours_Studied": hours_studied,
            "Attendance": attendance,
            "Parental_Involvement": parental_inv,
            "Access_to_Resources": access_res,
            "Extracurricular_Activities": extracurricular,
            "Sleep_Hours": sleep_hours,
            "Previous_Scores": previous_scores,
            "Motivation_Level": motivation,
            "Internet_Access": internet,
            "Tutoring_Sessions": tutoring_sessions,
            "Family_Income": family_income,
            "Teacher_Quality": teacher_qual,
            "School_Type": school_type,
            "Peer_Influence": peer_inf,
            "Physical_Activity": physical_activity,
            "Learning_Disabilities": learning_dis,
            "Parental_Education_Level": parental_edu,
            "Distance_from_Home": distance,
            "Gender": gender
        }])

        pred_class = pipeline.predict(input_data)[0]
        pred_proba = pipeline.predict_proba(input_data)[0]
        prob_tidak_tuntas = pred_proba[0] * 100
        prob_tuntas = pred_proba[1] * 100

        st.divider()
        st.subheader("Hasil Analisis Prediksi")

        res_col1, res_col2 = st.columns([1.3, 1])
        with res_col1:
            if pred_class == 1:
                st.success(f"### ✅ STATUS: DIPREDIKSI TUNTAS (Exam Score ≥ {threshold_score})")
                st.write(
                    "Siswa memiliki kombinasi kebiasaan belajar, tingkat kehadiran, dan dukungan lingkungan "
                    "yang memadai untuk mencapai target ketuntasan ujian."
                )
            else:
                st.error(f"### ⚠️ STATUS: PERLU BIMBINGAN TAMBAHAN (Exam Score < {threshold_score})")
                st.write(
                    "Siswa berisiko tidak mencapai batas ketuntasan. Disarankan intervensi berupa penambahan "
                    "jam belajar mandiri, peningkatan kehadiran, atau sesi bimbingan belajar (*tutoring*)."
                )

        with res_col2:
            st.metric(label="Probabilitas Tuntas (Kelas 1)", value=f"{prob_tuntas:.2f}%")
            st.progress(int(round(prob_tuntas)))
            st.caption(f"Probabilitas Perlu Bimbingan (Kelas 0): {prob_tidak_tuntas:.2f}%")

# ------------------------------------------------------------------------------
# TAB 2: KOMPARASI & EVALUASI MODEL
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Perbandingan 3 Algoritma Klasifikasi (5-Fold Stratified CV)")
    comp_df = load_comparison()
    if comp_df is not None:
        st.dataframe(comp_df.drop(columns=["Best Params"], errors="ignore"), use_container_width=True)
    else:
        st.info("File 'model_comparison.csv' tidak ditemukan di folder aplikasi.")

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.markdown("**Kurva ROC (Perbandingan 3 Model)**")
        try:
            st.image("roc_curve_comparison.png", use_container_width=True)
        except Exception:
            st.warning("Gambar 'roc_curve_comparison.png' tidak ditemukan.")

    with img_col2:
        st.markdown(f"**Confusion Matrix ({model_name})**")
        try:
            st.image("confusion_matrix_best.png", use_container_width=True)
        except Exception:
            st.warning("Gambar 'confusion_matrix_best.png' tidak ditemukan.")

# ------------------------------------------------------------------------------
# TAB 3: INFORMASI & BATAS PENGGUNAAN MODEL
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Metodologi & Batas Penggunaan Model (Model Limitations)")
    st.markdown(f"""
    * **Arsitektur Pipeline:** `ColumnTransformer` (*SimpleImputer* + *StandardScaler* untuk fitur numerik; *SimpleImputer* + *OneHotEncoder* untuk fitur kategorikal) yang terintegrasi langsung dengan **{model_name}** (`kernel='linear'`, `C=10`).
    * **Performa Evaluasi:** Mencapai **Test ROC-AUC = 0.9953**, **Accuracy = 98.18%**, dan **F1-Score = 0.9802** pada 1.322 data uji.
    * **Batas Penggunaan (*Limitations*):**
      1. **Ketergantungan Threshold:** Klasifikasi menggunakan ambang batas tetap (`Exam_Score >= {threshold_score}`). Jika standar KKM institusi berubah, model perlu dilatih ulang.
      2. **Karakteristik Dataset Publik:** Model dilatih menggunakan dataset *Student Performance Factors* dari Kaggle yang memiliki korelasi linear sangat kuat antar fitur akademik; performa dapat berbeda jika langsung diterapkan pada data sekolah riil tanpa kalibrasi ulang.
      3. **Alat Bantu Keputusan:** Prediksi model berfungsi sebagai *early warning system* (sistem peringatan dini) bagi guru/wali kelas, bukan sebagai vonis mutlak terhadap kemampuan siswa.
    """)
