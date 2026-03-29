import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# --- 1. CONFIG & STYLING ---
st.set_page_config(
    page_title="Superstore Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# CSS
st.markdown("""
    <style>
    /* 1. Warna Background Utama (Gelap) */
    .stApp {
        background-color: #0e1117;
    }

    /* 2. Kartu Metrik (Putih Bersih) */
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 2px solid #1f77b4 !important;
        padding: 15px !important;
        border-radius: 10px !important;
    }

    /* 3. PAKSA WARNA TEKS (Hitam Pekat) */
    div[data-testid="stMetric"] label, 
    div[data-testid="stMetric"] div[data-testid="stMetricValue"],
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important; /* Untuk browser berbasis Chrome */
    }

    /* 4. Ukuran Font agar lebih tegas */
    div[data-testid="stMetricValue"] > div {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA ENGINE ---
@st.cache_data
def load_and_clean_data():
    try:
        # Gunakan openpyxl engine untuk file .xlsx
        df = pd.read_excel('SuperStore.xlsx', engine='openpyxl')
        
        # Standardisasi kolom (Logika Deni yang sudah solid)
        df.columns = [c.strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]
        
        df = df.drop_duplicates()
        df = df.dropna(subset=['sales', 'quantity', 'profit'])
        
        # Feature Engineering
        df['order_date'] = pd.to_datetime(df['order_date'])
        df['month'] = df['order_date'].dt.month
        df['month_name'] = df['order_date'].dt.month_name()
        df['unit_price'] = df['sales'] / df['quantity']
        
        return df
    except Exception as e:
        st.error(f"❌ Critical Error: {e}")
        return pd.DataFrame()

df = load_and_clean_data()

# --- 3. DASHBOARD LOGIC ---
if not df.empty:
    st.title("SuperStore Business Intelligence")
    st.markdown(f"**Data Science Student:** Deni Somantri | **Project:** Misi 15-PS 19")
    st.divider()

    # --- TOP METRICS ---
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Revenue", f"${df['sales'].sum():,.0f}")
    with m2:
        st.metric("Total Profit", f"${df['profit'].sum():,.0f}", 
                  delta=f"{(df['profit'].sum()/df['sales'].sum()*100):.1f}% Margin")
    with m3:
        st.metric("Avg. Discount", f"{(df['discount'].mean()*100):.1f}%")
    with m4:
        st.metric("Transaction Count", f"{len(df):,}")

    # --- NAVIGATION TABS ---
    tab_eda, tab_ml, tab_data = st.tabs(["📈 Market Analysis", "🤖 Sales Predictor", "📋 Raw Data"])

    with tab_eda:
        st.subheader("Business Insight & Performance")
        
        c1, c2 = st.columns([6, 4])
        
        with c1:
            # Tren Penjualan Bulanan (Lebih detail)
            trend_data = df.groupby(['month', 'month_name'])['sales'].sum().reset_index().sort_values('month')
            fig_trend = px.area(trend_data, x='month_name', y='sales', 
                                title="Monthly Sales Velocity",
                                color_discrete_sequence=['#3366CC'])
            fig_trend.update_layout(xaxis_title="Month", yaxis_title="Revenue ($)")
            st.plotly_chart(fig_trend, use_container_width=True)

        with c2:
            # Distribusi Kategori
            cat_data = df.groupby('category')['sales'].sum().reset_index()
            fig_pie = px.pie(cat_data, values='sales', names='category', 
                             title="Revenue by Category", hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("---")
        st.subheader("Strategic Correlation: Discount vs Profitability")
        
        # Scatter Plot Profesional
        fig_scatter = px.scatter(df, x='discount', y='profit', color='category',
                                 size='sales', hover_data=['product_name'],
                                 title="How Discounting Impacts Your Margin",
                                 labels={'discount': 'Discount Rate', 'profit': 'Profit ($)'},
                                 color_discrete_sequence=px.colors.qualitative.Pastel)
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Loss Zone")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tab_ml:
        st.subheader("🤖 Sales Forecasting & Promo Recommender")
        st.info("Model: Random Forest Regressor | Feature: Category & seasonality (Month)")
      
        # --- RINGKASAN STRATEGIS (NARASI KESIMPULAN) ---
       
        st.subheader("📌 Executive Summary & ML Formulation")
        st.markdown(f"**Definisi Masalah:** Masalah didefinisikan sebagai **optimasi margin profit melalui kontrol diskon**. Sering terjadi ketidaktepatan strategi di mana diskon besar diberikan saat tingkat penjualan sedang tinggi, yang justru merugikan perusahaan.")
        st.markdown(f"**Formulasi Machine Learning:** Strategi ML yang dipilih adalah **Regression Analysis (Random Forest)** untuk memprediksi volume permintaan (*demand forecasting*) berdasarkan kategori dan tren bulanan.")
        st.markdown(f"**Logika Keputusan:** Jika prediksi permintaan melebihi ambang batas **1.2x rata-rata historis**, sistem secara otomatis merekomendasikan **penahanan promo** untuk mencegah kanibalisasi profit. Sebaliknya, jika di bawah ambang batas, promo disarankan untuk memicu volume penjualan.")

        # --- ML ENGINE ---
        le = LabelEncoder()
        df_ml = df[['category', 'month', 'sales', 'quantity']].copy()
        df_ml['category_enc'] = le.fit_transform(df_ml['category'])

        X = df_ml[['category_enc', 'month']]
        y = df_ml['sales']

        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model.fit(X, y)

        # --- INPUT AREA ---
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            input_cat = st.selectbox("🎯 Target Category", df['category'].unique(), key="ml_cat")
            # Mengambil list nama bulan yang tersedia di data
            month_options = df.sort_values('month')['month_name'].unique().tolist()
            input_month_name = st.select_slider("📅 Target Month", options=month_options)
            
            # Mapping nama bulan ke angka
            month_map = {name: i for i, name in enumerate(month_options, 1)}
            sel_month = month_map[input_month_name]

        with col_in2:
            cat_encoded = le.transform([input_cat])[0]
            prediction = model.predict([[cat_encoded, sel_month]])[0]
            
            st.write("### Prediction Result")
            st.metric("Estimated Sales Volume", f"${prediction:,.2f}")

        st.divider()
# --- 4. LOGIKA REKOMENDASI ---
        avg_sales_cat = df[df['category'] == input_cat]['sales'].mean()
        
        c_res1, c_res2 = st.columns([1, 2])
        with c_res1:
            if prediction > avg_sales_cat * 1.2:
                st.error("### 🛑 JANGAN BERI DISKON")
                status_txt = "High Demand Prediction"
            else:
                st.success("### ✅ BOLEH BERI DISKON")
                status_txt = "Normal/Low Demand"
        
        with c_res2:
            st.write(f"**Analisis:** Kategori **{input_cat}** pada bulan **{input_month_name}** diprediksi memiliki performa *{status_txt}*.")
            st.write(f"Benchmark rata-rata penjualan kategori ini: **${avg_sales_cat:,.2f}**")
# --- 5. AREA BUKTI DATA & HISTORICAL ---
        st.markdown("---")
        st.subheader(f"📊 Evidence & Historical Data: {input_cat}")
        
        # Filter data otomatis berdasarkan kategori yang dipilih user di atas
        evidence_df = df[df['category'] == input_cat].sort_values('order_date', ascending=False)
        
        ev_col1, ev_col2 = st.columns([1, 1])
        with ev_col1:
            st.write(f"**Tren Historis Real Data ({input_cat})**")
            # Grafik untuk membuktikan tren asli di lapangan
            cat_trend = evidence_df.groupby('month_name')['sales'].mean().reindex(month_options).reset_index()
            fig_ev = px.line(cat_trend, x='month_name', y='sales', markers=True)
            fig_ev.update_traces(line_color='#FF4B4B')
            st.plotly_chart(fig_ev, width='stretch')

        with ev_col2:
            st.write(f"**Audit Transaksi Terakhir ({input_cat})**")
            # Menampilkan tabel data mentah sebagai bukti konkret
            st.dataframe(evidence_df[['order_date', 'customer_name', 'sales', 'profit', 'discount']].head(10), 
                         width='stretch')
        
        st.caption(f"Tabel di atas menampilkan baris data historis terverifikasi untuk kategori {input_cat} yang berfungsi sebagai dataset dasar dalam proses pelatihan model prediksi AI.")
   
# --- 6. TAB DATA EXPLORER --- 
    with tab_data:
        st.subheader("📋 Dataset Explorer")
        st.write("Di bawah ini adalah seluruh data mentah dari file SuperStore.xlsx yang telah dibersihkan:")
        
        # UPDATE: Menggunakan width='stretch' agar sesuai versi terbaru
        st.dataframe(df, width='stretch')
        
        # Fitur tambahan agar lebih profesional: Tombol Download CSV
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name='cleaned_superstore_data.csv',
            mime='text/csv',
        )

# --- 7. HANDLING JIKA FILE TIDAK ADA ---
else:
    st.error("🚨 Dashboard tidak dapat dimuat!")
    st.info("Pastikan file **'SuperStore.xlsx'** sudah berada di folder yang sama dengan file **app.py** kamu.")
    st.markdown("""
        **Langkah perbaikan:**
        1. Cek nama file (harus pas: SuperStore.xlsx).
        2. Pastikan terminal diarahkan ke folder yang benar.
        3. Instal library yang dibutuhkan: `pip install pandas streamlit openpyxl scikit-learn plotly`.
    """)