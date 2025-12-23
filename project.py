import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.decomposition import PCA

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Clustering Facebook Marketplace",
    layout="wide"
)

st.title("📊 Clustering Facebook Marketplace (K-Means)")
st.write("Aplikasi analisis interaksi postingan menggunakan algoritma K-Means Clustering")

# =========================
# LOAD DATA
# =========================
st.sidebar.header("📂 Sumber Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload file CSV (opsional)",
    type=["csv"]
)

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.sidebar.success("File berhasil di-upload")
else:
    try:
        df = pd.read_csv("Facebook_Marketplace_data.csv")
        st.sidebar.success("File default berhasil dimuat")
    except:
        st.sidebar.warning("Upload file CSV untuk memulai")
        st.stop()

# =========================
# TAMPIL DATA
# =========================
st.subheader("📄 Data Awal")
st.dataframe(df.head())

# =========================
# PREPROCESSING
# =========================
numeric_cols = [
    'num_reactions', 'num_comments', 'num_shares', 'num_likes',
    'num_loves', 'num_wows', 'num_hahas', 'num_sads', 'num_angrys'
]

missing_cols = [c for c in numeric_cols if c not in df.columns]
if missing_cols:
    st.error(f"Kolom tidak ditemukan: {missing_cols}")
    st.stop()

data = df[numeric_cols].fillna(0)

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

# =========================
# ELBOW METHOD
# =========================
st.subheader("📐 Elbow Method")

inertia = []
K = range(1, 11)

for k_elbow in K:
    km = KMeans(n_clusters=k_elbow, random_state=42, n_init=10)
    km.fit(data_scaled)
    inertia.append(km.inertia_)

fig_elbow, ax = plt.subplots()
ax.plot(K, inertia, "bo-")
ax.set_xlabel("Jumlah Cluster (k)")
ax.set_ylabel("Inertia (SSE)")
ax.set_title("Elbow Method")
st.pyplot(fig_elbow)

# =========================
# PILIH JUMLAH CLUSTER
# =========================
st.sidebar.header("⚙️ Parameter Clustering")
k = st.sidebar.slider("Jumlah Cluster (k)", 2, 10, 4)

if st.sidebar.button("🚀 Proses Clustering"):

    # =========================
    # K-MEANS
    # =========================
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(data_scaled)

    # =========================
    # HASIL CLUSTER
    # =========================
    st.subheader("📊 Jumlah Data per Cluster")
    st.bar_chart(df["Cluster"].value_counts().sort_index())

    st.subheader("📈 Rata-rata Fitur Tiap Cluster")
    cluster_means = df.groupby("Cluster")[numeric_cols].mean()
    st.dataframe(cluster_means)

    # =========================
    # SCATTER REACTIONS vs LIKES
    # =========================
    st.subheader("🔵 Scatter Plot: Reactions vs Likes")

    fig_rl, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        df["num_reactions"],
        df["num_likes"],
        c=df["Cluster"],
        cmap="viridis",
        alpha=0.7
    )
    ax.set_xlabel("Jumlah Reactions")
    ax.set_ylabel("Jumlah Likes")
    ax.set_title("Reactions vs Likes")
    plt.colorbar(sc, ax=ax, label="Cluster")
    st.pyplot(fig_rl)

    # =========================
    # SCATTER PER JENIS REAKSI
    # =========================
    st.subheader("🟢 Scatter Plot per Jenis Reaksi")

    reaction_cols = [
        'num_likes',
        'num_loves',
        'num_wows',
        'num_hahas',
        'num_sads',
        'num_angrys'
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, col in enumerate(reaction_cols):
        sc = axes[i].scatter(
            df["num_reactions"],
            df[col],
            c=df["Cluster"],
            cmap="viridis",
            alpha=0.7
        )
        axes[i].set_xlabel("Jumlah Reactions")
        axes[i].set_ylabel(col.replace("num_", "").capitalize())
        axes[i].set_title(f"Reactions vs {col.replace('num_', '').capitalize()}")

    cbar = fig.colorbar(sc, ax=axes, shrink=0.8)
    cbar.set_label("Cluster")

    plt.suptitle("Visualisasi Jenis Reaksi per Cluster", fontsize=16)
    plt.tight_layout()
    st.pyplot(fig)

    # =========================
    # EVALUASI
    # =========================
    st.subheader("🧪 Evaluasi Clustering")

    sil = silhouette_score(data_scaled, df["Cluster"])
    dbi = davies_bouldin_score(data_scaled, df["Cluster"])
    ch = calinski_harabasz_score(data_scaled, df["Cluster"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Silhouette Score", round(sil, 4))
    c2.metric("Davies-Bouldin Index", round(dbi, 4))
    c3.metric("Calinski-Harabasz Index", round(ch, 2))

    # =========================
    # PENJELASAN OTOMATIS
    # =========================
    st.subheader("📝 Penjelasan Otomatis Hasil Clustering")

    cluster_counts = df["Cluster"].value_counts()
    largest_cluster = cluster_counts.idxmax()
    largest_count = cluster_counts.max()

    dominant_feature = cluster_means.loc[largest_cluster].idxmax()
    dominant_value = cluster_means.loc[largest_cluster].max()

    explanation = f"""
    Berdasarkan hasil clustering menggunakan algoritma K-Means dengan jumlah cluster sebanyak **{k}**, 
    diperoleh bahwa **Cluster {largest_cluster}** merupakan cluster dengan jumlah data terbanyak, 
    yaitu sebanyak **{largest_count} postingan**.

    Cluster ini memiliki karakteristik utama berupa dominasi interaksi **{dominant_feature.replace('num_', '').capitalize()}** 
    dengan nilai rata-rata sebesar **{dominant_value:.2f}**, yang menunjukkan bahwa jenis reaksi tersebut 
    paling menonjol dibandingkan fitur lainnya.

    Nilai **Silhouette Score sebesar {sil:.3f}** mengindikasikan kualitas pemisahan cluster yang 
    {"baik" if sil > 0.5 else "cukup"}.
    Sementara itu, **Davies-Bouldin Index sebesar {dbi:.3f}** menunjukkan tingkat kemiripan antar cluster yang 
    {"rendah" if dbi < 1 else "sedang"}.
    Nilai **Calinski-Harabasz Index sebesar {ch:.2f}** menguatkan bahwa struktur cluster yang terbentuk 
    memiliki variasi antar cluster yang cukup jelas.
    """

    st.markdown(explanation)

    # =========================
    # PCA VISUALIZATION
    # =========================
    st.subheader("🧭 Visualisasi Cluster (PCA)")

    pca = PCA(n_components=2)
    data_pca = pca.fit_transform(data_scaled)

    fig_pca, ax = plt.subplots(figsize=(7, 6))
    sc_pca = ax.scatter(
        data_pca[:, 0],
        data_pca[:, 1],
        c=df["Cluster"],
        cmap="rainbow",
        alpha=0.7
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("K-Means Clustering dengan PCA")
    plt.colorbar(sc_pca, ax=ax, label="Cluster")
    st.pyplot(fig_pca)
        # =========================
    # AUTO KESIMPULAN & REKOMENDASI POSTINGAN
    # =========================
    st.subheader("📌 Kesimpulan & Highlight Strategi Postingan")

    # Hitung total interaksi per cluster
    cluster_means["total_interaction"] = (
        cluster_means["num_reactions"] +
        cluster_means["num_comments"] +
        cluster_means["num_shares"]
    )

    best_cluster = cluster_means["total_interaction"].idxmax()
    worst_cluster = cluster_means["total_interaction"].idxmin()

    # Ambil fitur reaksi saja (tanpa total_interaction)
    reaction_features = [
        'num_likes', 'num_loves', 'num_wows',
        'num_hahas', 'num_sads', 'num_angrys'
    ]

    best_reactions = (
        cluster_means.loc[best_cluster, reaction_features]
        .sort_values(ascending=False)
        .head(3)
    )

    worst_reactions = (
        cluster_means.loc[worst_cluster, reaction_features]
        .sort_values()
        .head(3)
    )

    # =========================
    # KESIMPULAN UMUM
    # =========================
    st.markdown(f"""
    Berdasarkan hasil clustering menggunakan algoritma **K-Means** dengan jumlah cluster sebanyak **{k}**, 
    diperoleh bahwa **Cluster {best_cluster}** merupakan cluster dengan performa interaksi terbaik. 
    Cluster ini memiliki nilai rata-rata total interaksi paling tinggi dibandingkan cluster lainnya.

    Sebaliknya, **Cluster {worst_cluster}** menunjukkan tingkat interaksi paling rendah sehingga 
    perlu mendapatkan perhatian khusus dalam upaya peningkatan kualitas konten postingan.
    """)

    # =========================
    # YANG PERLU DIPERTAHANKAN
    # =========================
    st.markdown("### ✅ Aspek yang Perlu Dipertahankan")

    for feat, val in best_reactions.items():
        st.markdown(
            f"- **{feat.replace('num_', '').capitalize()}** "
            f"memiliki nilai rata-rata tinggi (**{val:.2f}**), "
            f"menunjukkan respons positif audiens yang perlu dipertahankan."
        )

    # =========================
    # YANG PERLU DIPERBAIKI
    # =========================
    st.markdown("### ⚠️ Aspek yang Perlu Diperbaiki")

    for feat, val in worst_reactions.items():
        st.markdown(
            f"- **{feat.replace('num_', '').capitalize()}** "
            f"memiliki nilai rata-rata rendah (**{val:.2f}**), "
            f"sehingga perlu ditingkatkan melalui optimasi konten."
        )

    # =========================
    # REKOMENDASI PRAKTIS
    # =========================
    st.markdown("### 🎯 Rekomendasi Strategi Peningkatan Postingan")

    st.markdown("""
    Berdasarkan karakteristik cluster dengan performa terbaik dan terendah, beberapa strategi yang 
    dapat diterapkan untuk meningkatkan efektivitas postingan Facebook Marketplace antara lain:
    
    - Mempertahankan format konten yang mampu memicu reaksi positif seperti *likes* dan *loves*.
    - Meningkatkan kualitas visual dan deskripsi produk untuk mendorong reaksi emosional pengguna.
    - Menambahkan ajakan interaksi (*call-to-action*) guna meningkatkan komentar.
    - Mengoptimalkan waktu unggah postingan agar potensi jangkauan dan *share* lebih tinggi.
    """)


    # =========================
    # DOWNLOAD HASIL
    # =========================
    st.subheader("⬇️ Download Hasil")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV dengan Cluster",
        csv,
        "hasil_clustering.csv",
        "text/csv"
    )

else:
    st.info("Klik **🚀 Proses Clustering** untuk menjalankan analisis")
