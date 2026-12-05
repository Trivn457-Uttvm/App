import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from config import Config
from app import menu

st.set_page_config(page_title="Dự đoán AI", page_icon="🤖", layout="centered")
menu()

st.title("🤖 Dự đoán tổng số giờ tập Calisthenics mỗi tuần")
st.write("Sử dụng mô hình **Hồi quy tuyến tính đa biến (Multiple Linear Regression)** để dự đoán thời gian tập luyện dựa trên thông tin cá nhân.")

@st.cache_resource
def train_model():
    df = pd.read_csv(Config.TRAIN_PATH)
    # Làm sạch dữ liệu trước khi huấn luyện
    df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
    df = df[~((df["Tuoi"] < 18) & (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))]

    features = ["Tuoi", "Gioi_tinh", "Khu_vuc", "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap", "Muc_tieu_tap_luyen"]
    target = "Tong_gio_tap_moi_tuan"

    X = df[features]
    y = df[target]

    categorical_cols = ["Gioi_tinh", "Khu_vuc", "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap", "Muc_tieu_tap_luyen"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ],
        remainder="passthrough"
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    pipeline.fit(X, y)

    # Tính toán chỉ số đánh giá mô hình
    y_pred = pipeline.predict(X)
    metrics = {
        "r2": r2_score(y, y_pred),
        "mae": mean_absolute_error(y, y_pred),
        "mse": mean_squared_error(y, y_pred)
    }
    return pipeline, df, metrics

try:
    model, df_train, metrics = train_model()
except FileNotFoundError:
    st.error(f"Không tìm thấy file dữ liệu tại `{Config.TRAIN_PATH}`.")
    st.stop()

# Form nhập liệu dự đoán
st.subheader("Nhập thông tin người tập")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        tuoi = st.number_input("Độ tuổi:", min_value=10, max_value=80, value=18)
        gioi_tinh = st.selectbox("Giới tính:", options=df_train["Gioi_tinh"].unique())
        khu_vuc = st.selectbox("Khu vực:", options=df_train["Khu_vuc"].unique())
    with col2:
        tinh_trang = st.selectbox("Tình trạng học tập / làm việc:", options=df_train["Tinh_trang_hoc_tap_lam_viec"].unique())
        kinh_nghiem = st.selectbox("Kinh nghiệm tập luyện:", options=df_train["Kinh_nghiem_tap"].unique())
        muc_tieu = st.selectbox("Mục tiêu tập luyện:", options=df_train["Muc_tieu_tap_luyen"].unique())

    submitted = st.form_submit_button("Dự đoán số giờ tập", type="primary")

if submitted:
    if tuoi < 18 and tinh_trang == "Đi làm":
        st.warning("⚠️ Lưu ý: Trong tập dữ liệu huấn luyện, nhóm dưới 18 tuổi thường là Học sinh/Sinh viên.")

    input_df = pd.DataFrame([{
        "Tuoi": tuoi,
        "Gioi_tinh": gioi_tinh,
        "Khu_vuc": khu_vuc,
        "Tinh_trang_hoc_tap_lam_viec": tinh_trang,
        "Kinh_nghiem_tap": kinh_nghiem,
        "Muc_tieu_tap_luyen": muc_tieu
    }])

    prediction = model.predict(input_df)[0]
    prediction = max(0.0, prediction)  # Đảm bảo số giờ không bị âm

    st.success(f"### ⏱️ Dự đoán tổng thời gian tập: **{prediction:.2f} giờ / tuần**")

# Hiển thị độ chính xác của mô hình
with st.expander("Xem chỉ số đánh giá mô hình (Metrics)"):
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", f"{metrics['r2']:.4f}")
    c2.metric("MAE (Sai số tuyệt đối TB)", f"{metrics['mae']:.4f}")
    c3.metric("MSE (Sai số bình phương TB)", f"{metrics['mse']:.4f}")