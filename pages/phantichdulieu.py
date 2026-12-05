import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import streamlit as st

from app import menu

# Nếu bạn có file config.py riêng thì có thể dùng Config.TEST_PATH
DATA_PATH = "test.csv"


def clean_calisthenics_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
    df = df.sort_values(
        by=["Khu_vuc", "Tuoi"],
        ascending=[True, True],
    ).reset_index(drop=True)
    df = df[~((df["Tuoi"] < 18) & (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))].reset_index(drop=True)
    return df


menu()

st.header("Khám phá dữ liệu & Hồi quy tuyến tính (Calisthenics)")[cite: 1]

if "raw_df" not in st.session_state:
    try:
        st.session_state["raw_df"] = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        st.error(f"Không tìm thấy file `{DATA_PATH}`. Hãy kiểm tra lại đường dẫn dữ liệu.")[cite: 1]
        st.stop()

raw_df = st.session_state["raw_df"]

use_cleaned = st.checkbox("Sử dụng dữ liệu đã làm sạch", value=True)
df = clean_calisthenics_data(raw_df) if use_cleaned else raw_df.copy()

# 1. Thống kê nhanh
st.subheader("Thống kê tổng quan")[cite: 1]
col1, col2, col3 = st.columns(3)
col1.metric("Số mẫu", len(df))
col2.metric("Độ tuổi trung bình", f"{df['Tuoi'].mean():.2f}")[cite: 1]

valid_goals = df["Muc_tieu_tap_luyen"].value_counts().drop("Chưa xác định", errors="ignore")
top_goal = valid_goals.idxmax() if not valid_goals.empty else "Không có"
col3.metric("Mục tiêu phổ biến nhất", top_goal)[cite: 1]

with st.expander("Xem bảng dữ liệu và thông tin thiếu"):
    st.dataframe(df, use_container_width=True)
    st.write("Số giá trị thiếu theo cột:", df.isnull().sum())

# 2. Biểu đồ phân bố độ tuổi & tương quan
st.subheader("Biểu đồ dữ liệu")[cite: 1]
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_age, ax_age = plt.subplots()
    df["Tuoi"].value_counts().sort_index().plot(kind="line", marker="o", ax=ax_age)
    ax_age.set_title("Phân bố độ tuổi")[cite: 1]
    ax_age.set_xlabel("Tuổi")[cite: 1]
    ax_age.set_ylabel("Số người")[cite: 1]
    st.pyplot(fig_age)

with chart_col2:
    fig_sc, ax_sc = plt.subplots()
    ax_sc.scatter(df["Tuoi"], df["Tong_gio_tap_moi_tuan"], label="Dữ liệu thực tế")[cite: 1]
    if st.session_state.get("trained") and "lr_model" in st.session_state:
        x_line = np.linspace(df["Tuoi"].min(), df["Tuoi"].max(), 100).reshape(-1, 1)
        y_line = st.session_state["lr_model"].predict(x_line)
        ax_sc.plot(x_line, y_line, color="red", label="Đường hồi quy")[cite: 1]
        ax_sc.legend()
    ax_sc.set_title("Mối quan hệ giữa tuổi và thời gian tập")[cite: 1]
    ax_sc.set_xlabel("Tuổi")[cite: 1]
    ax_sc.set_ylabel("Tổng giờ tập mỗi tuần")[cite: 1]
    st.pyplot(fig_sc)

# 3. Huấn luyện & đánh giá mô hình Linear Regression
st.subheader("Mô hình hồi quy tuyến tính (Tuổi → Tổng giờ tập/tuần)")[cite: 1]

feature_col = st.selectbox("Chọn biến đầu vào (X)", ["Tuoi"])
target_col = "Tong_gio_tap_moi_tuan"

X = df[[feature_col]]
y = df[target_col]

if "lr_model" not in st.session_state:
    st.session_state["lr_model"] = LinearRegression()
    st.session_state["trained"] = False

if st.button("Huấn luyện mô hình"):
    st.write("Đang huấn luyện...")
    model = LinearRegression()
    model.fit(X, y)
    st.session_state["lr_model"] = model
    st.session_state["trained"] = True
    st.success("Mô hình đã huấn luyện xong!")

if st.button("Đánh giá mô hình"):
    if not st.session_state.get("trained"):
        st.warning("Hãy huấn luyện mô hình trước!")
    else:
        model = st.session_state["lr_model"]
        y_pred = model.predict(X)
        st.markdown(f"**Phương trình hồi quy:** `y = {model.coef_[0]:.4f}x + {model.intercept_:.4f}`")[cite: 1]
        st.write(f"- **R2 Score:** `{r2_score(y, y_pred):.6f}`")[cite: 1]
        st.write(f"- **MAE:** `{mean_absolute_error(y, y_pred):.6f}`")[cite: 1]
        st.write(f"- **MSE:** `{mean_squared_error(y, y_pred):.6f}`")[cite: 1]

# 4. Dự đoán thử theo độ tuổi
st.subheader("Dự đoán tổng giờ tập mỗi tuần theo tuổi")[cite: 1]
input_age = st.number_input(
    "Nhập độ tuổi",
    min_value=int(df["Tuoi"].min()),
    max_value=int(df["Tuoi"].max()),
    value=int(round(df["Tuoi"].mean())),
    step=1,
)

if st.button("Dự đoán giờ tập"):
    if not st.session_state.get("trained"):
        st.warning("Hãy huấn luyện mô hình trước!")
    else:
        model = st.session_state["lr_model"]
        pred_hours = model.predict(pd.DataFrame({feature_col: [input_age]}))[0]
        st.write(f"Người **{input_age} tuổi** được dự đoán tập khoảng **{pred_hours:.2f} giờ/tuần**.")[cite: 1]