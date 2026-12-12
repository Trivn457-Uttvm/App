import math
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from app import menu

st.set_page_config(page_title="Phân tích dữ liệu", page_icon="📊", layout="wide")
menu()

DATA_PATH = "test.csv"

def clean_calisthenics_data(raw_df):
    df = raw_df.copy()
    df["Tuoi"] = pd.to_numeric(df["Tuoi"], errors="coerce")
    df["Tong_gio_tap_moi_tuan"] = pd.to_numeric(
        df["Tong_gio_tap_moi_tuan"], errors="coerce"
    )
    df = df.dropna(subset=["Tuoi", "Tong_gio_tap_moi_tuan"])
    df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
    df = df[
        ~((df["Tuoi"] < 18) &
          (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))
    ]
    return df.reset_index(drop=True)

st.header("Khám phá dữ liệu Calisthenics")

try:
    raw_df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    st.error(f"Không tìm thấy file `{DATA_PATH}`. Đặt file này ở thư mục gốc dự án.")
    st.stop()

required_columns = [
    "Tuoi", "Muc_tieu_tap_luyen", "Khu_vuc",
    "Tinh_trang_hoc_tap_lam_viec", "Tong_gio_tap_moi_tuan"
]
missing = [c for c in required_columns if c not in raw_df.columns]
if missing:
    st.error(f"Thiếu các cột dữ liệu: {missing}")
    st.write("Các cột hiện có:", list(raw_df.columns))
    st.stop()

use_cleaned = st.checkbox("Sử dụng dữ liệu đã làm sạch", value=True)
df = clean_calisthenics_data(raw_df) if use_cleaned else raw_df.copy()
df["Tuoi"] = pd.to_numeric(df["Tuoi"], errors="coerce")
df["Tong_gio_tap_moi_tuan"] = pd.to_numeric(
    df["Tong_gio_tap_moi_tuan"], errors="coerce"
)
df = df.dropna(subset=["Tuoi", "Tong_gio_tap_moi_tuan"]).reset_index(drop=True)

if df.empty:
    st.warning("Không có dữ liệu hợp lệ để phân tích.")
    st.stop()

st.subheader("Thống kê tổng quan")
c1, c2, c3 = st.columns(3)
c1.metric("Số mẫu", len(df))
c2.metric("Độ tuổi trung bình", f"{df['Tuoi'].mean():.2f}")
valid_goals = df["Muc_tieu_tap_luyen"].value_counts().drop(
    "Chưa xác định", errors="ignore"
)
c3.metric("Mục tiêu phổ biến nhất", valid_goals.idxmax() if not valid_goals.empty else "Không có")

with st.expander("Xem bảng dữ liệu và thông tin thiếu"):
    st.dataframe(df, use_container_width=True)
    st.write(df.isnull().sum())

st.subheader("Biểu đồ dữ liệu")
chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    fig_age, ax_age = plt.subplots()
    df["Tuoi"].value_counts().sort_index().plot(kind="line", marker="o", ax=ax_age)
    ax_age.set_title("Phân bố độ tuổi")
    ax_age.set_xlabel("Tuổi")
    ax_age.set_ylabel("Số người")
    st.pyplot(fig_age)
    plt.close(fig_age)

with chart_col2:
    fig_sc, ax_sc = plt.subplots()
    ax_sc.scatter(df["Tuoi"], df["Tong_gio_tap_moi_tuan"])
    ax_sc.set_title("Tuổi và thời gian tập luyện")
    ax_sc.set_xlabel("Tuổi")
    ax_sc.set_ylabel("Tổng giờ tập mỗi tuần")
    st.pyplot(fig_sc)
    plt.close(fig_sc)

st.subheader("Hồi quy tuyến tính đơn biến: Tuổi → Tổng giờ tập/tuần")
st.caption("Trang này chỉ dùng tuổi làm biến đầu vào. Trang Dự đoán AI dùng nhiều biến đầu vào.")

if len(df) < 10:
    st.warning("Cần ít nhất 10 mẫu để chia dữ liệu và đánh giá R² trên tập kiểm tra.")
    st.stop()

X = df[["Tuoi"]]
y = df["Tong_gio_tap_moi_tuan"]
test_count = max(2, math.ceil(len(df) * 0.2))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_count, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_test_pred = model.predict(X_test)

st.markdown(
    f"**Phương trình hồi quy:** `y = {model.coef_[0]:.4f}x + {model.intercept_:.4f}`"
)
c1, c2, c3 = st.columns(3)
c1.metric("R² tập kiểm tra", f"{r2_score(y_test, y_test_pred):.4f}")
c2.metric("MAE tập kiểm tra", f"{mean_absolute_error(y_test, y_test_pred):.4f}")
c3.metric("MSE tập kiểm tra", f"{mean_squared_error(y_test, y_test_pred):.4f}")

score = r2_score(y_test, y_test_pred)
if score < 0:
    st.warning("R² âm: mô hình dùng riêng tuổi dự đoán kém hơn baseline lấy trung bình trên tập kiểm tra.")
else:
    st.info("R² càng gần 1 thì mô hình giải thích biến động của dữ liệu kiểm tra càng tốt.")

st.caption(
    "R² có thể âm khi đánh giá trên dữ liệu kiểm tra; không lấy trị tuyệt đối "
    "hoặc ép về số dương. Tương quan/hồi quy không chứng minh quan hệ nhân quả."
)

st.subheader("Dự đoán giờ tập theo tuổi")
input_age = st.number_input(
    "Nhập độ tuổi",
    min_value=int(df["Tuoi"].min()),
    max_value=int(df["Tuoi"].max()),
    value=int(round(df["Tuoi"].mean())),
    step=1
)
pred_hours = float(model.predict(pd.DataFrame({"Tuoi": [input_age]}))[0])
st.success(f"Người {input_age} tuổi được mô hình ước lượng tập khoảng {max(0, pred_hours):.2f} giờ/tuần.")
