import math
import streamlit as st
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import Config
from app import menu

st.set_page_config(page_title="Dự đoán AI", page_icon="🤖", layout="centered")
menu()

st.title("🤖 Dự đoán tổng số giờ tập Calisthenics mỗi tuần")
st.write(
    "Mô hình hồi quy tuyến tính đa biến dự đoán số giờ tập từ tuổi, "
    "giới tính, khu vực, tình trạng học tập/làm việc, kinh nghiệm và mục tiêu."
)

FEATURES = [
    "Tuoi", "Gioi_tinh", "Khu_vuc",
    "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap",
    "Muc_tieu_tap_luyen"
]
TARGET = "Tong_gio_tap_moi_tuan"
CATEGORICAL = [
    "Gioi_tinh", "Khu_vuc", "Tinh_trang_hoc_tap_lam_viec",
    "Kinh_nghiem_tap", "Muc_tieu_tap_luyen"
]

@st.cache_data
def load_data():
    df = pd.read_csv(Config.TRAIN_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột dữ liệu: {missing}")

    df = df.copy()
    df["Tuoi"] = pd.to_numeric(df["Tuoi"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["Tuoi", TARGET])
    df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
    df = df[~((df["Tuoi"] < 18) & (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))]

    for col in CATEGORICAL:
        df[col] = df[col].fillna("Không xác định").astype(str)

    return df.reset_index(drop=True)

try:
    df_train = load_data()
except FileNotFoundError:
    st.error(f"Không tìm thấy dữ liệu: `{Config.TRAIN_PATH}`. Kiểm tra thư mục `data`.")
    st.stop()
except Exception as e:
    st.error(f"Không thể đọc dữ liệu: {e}")
    st.stop()

if len(df_train) < 10:
    st.error(
        f"Chỉ có {len(df_train)} dòng hợp lệ. Cần ít nhất 10 dòng để chia "
        "tập huấn luyện/kiểm tra và tính R² trên tập kiểm tra."
    )
    st.stop()

# Tách tập kiểm tra trước khi huấn luyện để đánh giá trên dữ liệu mô hình chưa thấy.
X = df_train[FEATURES]
y = df_train[TARGET]
test_count = max(2, math.ceil(len(df_train) * 0.2))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_count, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ],
    remainder="passthrough"
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)
y_train_pred = model.predict(X_train)

test_r2 = r2_score(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)

st.subheader("📊 Đánh giá mô hình")
st.caption(
    f"Dữ liệu gồm {len(df_train)} mẫu: {len(X_train)} mẫu huấn luyện "
    f"và {len(X_test)} mẫu kiểm tra (random_state=42)."
)

c1, c2, c3 = st.columns(3)
c1.metric("R² trên tập kiểm tra", f"{test_r2:.4f}")
c2.metric("MAE trên tập kiểm tra", f"{mae:.4f}")
c3.metric("MSE trên tập kiểm tra", f"{mse:.4f}")

with st.expander("Xem thêm chỉ số và giải thích R²"):
    st.write(f"**R² trên tập huấn luyện:** {train_r2:.4f}")
    st.write(f"**R² trên tập kiểm tra:** {test_r2:.4f}")
    st.write(
        "R² không bắt buộc luôn dương. R² = 1 là dự đoán hoàn hảo; "
        "R² = 0 tương đương dự đoán bằng giá trị trung bình của tập kiểm tra; "
        "R² âm nghĩa là mô hình dự đoán kém hơn cách lấy giá trị trung bình."
    )
    st.write(
        "Không nên tự đổi R² âm thành số dương hoặc lấy trị tuyệt đối, "
        "vì như vậy sẽ làm sai ý nghĩa đánh giá mô hình."
    )

if test_r2 < 0:
    st.warning(
        "R² đang âm trên tập kiểm tra. Điều này không phải lỗi tính toán mặc định: "
        "mô hình đang dự đoán kém hơn baseline lấy trung bình. Hãy kiểm tra chất "
        "lượng dữ liệu, số mẫu, biến đầu vào và mức độ liên hệ với số giờ tập."
    )
elif test_r2 < 0.3:
    st.info("R² còn thấp: các biến hiện tại giải thích được ít biến động của số giờ tập.")
else:
    st.success("Mô hình có khả năng giải thích một phần biến động của số giờ tập trên tập kiểm tra.")

st.divider()
st.subheader("🔮 Nhập thông tin để dự đoán")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        tuoi = st.number_input("Độ tuổi", min_value=10, max_value=80, value=18)
        gioi_tinh = st.selectbox("Giới tính", sorted(df_train["Gioi_tinh"].unique()))
        khu_vuc = st.selectbox("Khu vực", sorted(df_train["Khu_vuc"].unique()))
    with col2:
        tinh_trang = st.selectbox(
            "Tình trạng học tập / làm việc",
            sorted(df_train["Tinh_trang_hoc_tap_lam_viec"].unique())
        )
        kinh_nghiem = st.selectbox(
            "Kinh nghiệm tập luyện", sorted(df_train["Kinh_nghiem_tap"].unique())
        )
        muc_tieu = st.selectbox(
            "Mục tiêu tập luyện", sorted(df_train["Muc_tieu_tap_luyen"].unique())
        )

    submitted = st.form_submit_button("Dự đoán số giờ tập", type="primary")

if submitted:
    if tuoi < 18 and tinh_trang == "Đi làm":
        st.warning("Lưu ý: tổ hợp dưới 18 tuổi và Đi làm ít hoặc không xuất hiện trong dữ liệu đã lọc.")

    input_df = pd.DataFrame([{
        "Tuoi": tuoi,
        "Gioi_tinh": gioi_tinh,
        "Khu_vuc": khu_vuc,
        "Tinh_trang_hoc_tap_lam_viec": tinh_trang,
        "Kinh_nghiem_tap": kinh_nghiem,
        "Muc_tieu_tap_luyen": muc_tieu
    }])

    prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, prediction)
    st.success(f"### ⏱️ Dự đoán: **{prediction:.2f} giờ/tuần**")
    st.caption("Đây là ước lượng từ mô hình và dữ liệu hiện có, không phải kết quả chắc chắn.")
