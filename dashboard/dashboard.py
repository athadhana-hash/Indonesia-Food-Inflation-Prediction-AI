import streamlit as st
import pandas as pd
import joblib
import altair as alt
from pathlib import Path

st.set_page_config(page_title="Dashboard Prediksi Inflasi Pangan", layout="wide")

BASE = Path(__file__).resolve().parent.parent
LEAKY = ['inflation_momentum', 'rolling_3', 'inflation_rolling_3', 'inflation_rolling_6']
# Jika di notebook Anda juga membuang 'lag_inflation' (duplikat lag_1), tambahkan ke LEAKY di atas.


@st.cache_data
def load_data():
    d = pd.read_csv(BASE / 'dataset' / 'final_dataset.csv', parse_dates=['date'])
    d.columns = d.columns.str.strip().str.lower().str.replace(' ', '_')
    d = d.sort_values('date').reset_index(drop=True)
    d = d.drop(columns=LEAKY, errors='ignore')
    d = d.iloc[3:].reset_index(drop=True)  # sama persis dengan notebook
    return d


@st.cache_resource
def load_model():
    return joblib.load(BASE / 'model' / 'xgb_model.pkl')


df = load_data()
xgb_model = load_model()

try:
    FEATURES = list(xgb_model.feature_names_in_)
except AttributeError:
    FEATURES = list(xgb_model.get_booster().feature_names)

missing = [c for c in FEATURES if c not in df.columns]
if missing:
    st.error(f"Kolom berikut dibutuhkan model tetapi tidak ada di dataset: {missing}. "
             "Pastikan model dilatih ulang dengan dataset yang sama.")
    st.stop()

st.title("Dashboard Prediksi Inflasi Pangan")
st.caption("Data: BPS, Bank Indonesia, BMKG. Model: XGBoost (nowcasting, memakai data bulan berjalan).")

# =========================
# KPI
# =========================
st.subheader("Ringkasan Inflasi")

col1, col2, col3 = st.columns(3)
col1.metric("Rata-rata Inflasi", f"{df['inflation'].mean():.2f}%")
col2.metric("Inflasi Terakhir", f"{df['inflation'].iloc[-1]:.2f}%")
col3.metric("Perubahan Bulanan", f"{df['inflation'].diff().iloc[-1]:+.2f} pp")

# =========================
# FILTER & TREN
# =========================
year = st.selectbox("Pilih Tahun", sorted(df['date'].dt.year.unique()))
filtered_df = df[df['date'].dt.year == year]

st.subheader("Tren Inflasi")
trend = alt.Chart(filtered_df).mark_line(point=True).encode(
    x=alt.X('date:T', title='Bulan', axis=alt.Axis(format='%b %Y')),
    y=alt.Y('inflation:Q', title='Inflasi (%)'),
)
st.altair_chart(trend, use_container_width=True)

# =========================
# HUBUNGAN CABAI - INFLASI
# =========================
st.subheader("Hubungan Perubahan Harga Cabai dan Inflasi")
scatter = alt.Chart(df).mark_circle(size=70).encode(
    x=alt.X('chili_price_pct_change:Q', title='Perubahan harga cabai (%)'),
    y=alt.Y('inflation:Q', title='Inflasi (%)'),
    tooltip=[alt.Tooltip('date:T', format='%b %Y'), 'chili_price_pct_change', 'inflation'],
)
st.altair_chart(scatter, use_container_width=True)
st.caption("Setiap titik adalah satu bulan (seluruh periode data). "
           "Satu bulan dengan lonjakan harga cabai yang besar dapat memengaruhi kesan hubungan secara keseluruhan.")

# =========================
# FEATURE IMPORTANCE
# =========================
st.subheader("Faktor Utama yang Mempengaruhi Inflasi")

feature_importance = pd.Series(
    xgb_model.feature_importances_, index=FEATURES
).sort_values(ascending=False)

imp = feature_importance.head(10).reset_index()
imp.columns = ['fitur', 'importance']

imp_chart = alt.Chart(imp).mark_bar().encode(
    x=alt.X('importance:Q', title='Importance'),
    y=alt.Y('fitur:N', sort='-x', title=None),
)
st.altair_chart(imp_chart, use_container_width=True)

top_feature = feature_importance.index[0]

if top_feature == 'chili_price_pct_change':
    insight = "Perubahan harga cabai (%) adalah fitur dengan kontribusi terbesar pada model ini."
elif top_feature == 'chili_price':
    insight = "Harga cabai (level) adalah fitur dengan kontribusi terbesar pada model ini."
elif 'rice' in top_feature:
    insight = "Harga beras adalah fitur dengan kontribusi terbesar pada model ini."
elif 'lag' in top_feature:
    insight = "Inflasi bulan sebelumnya adalah fitur dengan kontribusi terbesar pada model ini."
else:
    insight = f"Fitur '{top_feature}' memiliki kontribusi terbesar pada model ini."

st.info(f"Insight utama: {insight}")
st.caption("Importance berasal dari model dengan data latih kecil (68 bulan) dan dapat berubah "
           "jika data atau seed berbeda.")

# =========================
# KONDISI TERAKHIR
# =========================
latest_inflation = df['inflation'].iloc[-1]

if latest_inflation > 1:
    st.error("⚠️ Inflasi bulan terakhir berada di atas 1 pp, perlu dipantau.")
elif latest_inflation < -1:
    st.warning("📉 Deflasi bulan terakhir berada di bawah -1 pp.")
else:
    st.success("✅ Inflasi bulan terakhir relatif stabil (antara -1 dan 1 pp).")

# =========================
# SIMULASI
# =========================
st.subheader("Simulasi Dampak Perubahan Harga Cabai")

chili_input = st.slider("Perubahan Harga Cabai (%)", -50, 100, 0)

prev_price = df['chili_price'].iloc[-2]  # harga bulan sebelum bulan terakhir

latest = df.iloc[[-1]][FEATURES].copy()
latest['chili_price_pct_change'] = chili_input
latest['chili_price'] = prev_price * (1 + chili_input / 100)  # level ikut berubah, konsisten

prediction = xgb_model.predict(latest)[0]

st.metric("Prediksi Inflasi", f"{prediction:.2f}%")
st.caption(
    f"Harga cabai disimulasikan menjadi Rp {latest['chili_price'].iloc[0]:,.0f} "
    f"(dari Rp {prev_price:,.0f}). Variabel lain dibuat tetap pada kondisi bulan terakhir. "
    "Ini analisis sensitivitas model, bukan hubungan sebab-akibat. Model berbasis pohon tidak "
    "mengekstrapolasi di luar rentang data latih, sehingga hasil pada perubahan ekstrem cenderung mendatar."
)

# =========================
# CATATAN METODOLOGI
# =========================
st.markdown("""
### 📝 Catatan Metodologi

- Model memakai harga komoditas dan curah hujan pada bulan yang sama dengan inflasi (nowcasting), bukan peramalan bulan depan.
- Evaluasi awal memakai hold-out 3 bulan terakhir (Okt-Des 2025), sehingga hasilnya belum bisa digeneralisasi.
- Fitur yang menyertakan nilai inflasi bulan berjalan (target leakage) telah dibuang dari model.
""")