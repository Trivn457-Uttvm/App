
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from app import menu

DATA_PATH = "test.csv"


# 1. Làm sạch dữ liệu
def clean_calisthenics_data(raw_df):
    df = raw_df.copy()

    df["Tuoi"] = pd.to_numeric(df["Tuoi"], errors="coerce")
    df["Tong_gio_tap_moi_tuan"] = pd.to_numeric(
        df["Tong_gio_tap_moi_tuan"], errors="coerce"
    )

    df = df.dropna(
        subset=["Tuoi", "Tong_gio_tap_moi_tuan"]
    )

    df = df[
        df["Muc_tieu_tap_luyen"] != "Chưa xác định"
    ]

    df = df.sort_values(
        by=["Khu_vuc", "Tuoi"],
        ascending=[True, True]
    ).reset_index(drop=True)

    df = df[
        ~(
            (df["Tuoi"] < 18) &
            (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm")
        )
    ].reset_index(drop=True)

    return df


# 2. Giao diện
menu()

st.header("Khám phá dữ liệu & Hồi quy tuyến tính (Calisthenics)")


# 3. Đọc dữ liệu
if "raw_df" not in st.session_state:
    try:
        st.session_state["raw_df"] = pd.read_csv(DATA_PATH)

    except FileNotFoundError:
        st.error(f"Không tìm thấy file {DATA_PATH}")
        st.stop()

raw_df = st.session_state["raw_df"]


# Kiểm tra cột dữ liệu
required_columns = [
    "Tuoi",
    "Muc_tieu_tap_luyen",
    "Khu_vuc",
    "Tinh_trang_hoc_tap_lam_viec",
    "Tong_gio_tap_moi_tuan"
]

missing_columns = [
    col for col in required_columns
    if col not in raw_df.columns
]

if missing_columns:
    st.error(f"Thiếu các cột dữ liệu: {missing_columns}")
    st.write("Các cột hiện có:", list(raw_df.columns))
    st.stop()


# 4. Chọn dữ liệu
use_cleaned = st.checkbox(
    "Sử dụng dữ liệu đã làm sạch",
    value=True
)

df = (
    clean_calisthenics_data(raw_df)
    if use_cleaned
    else raw_df.copy()
)

if df.empty:
    st.warning("Không có dữ liệu để phân tích.")
    st.stop()


# 5. Thống kê tổng quan
st.subheader("Thống kê tổng quan")

col1, col2, col3 = st.columns(3)

col1.metric("Số mẫu", len(df))

col2.metric(
    "Độ tuổi trung bình",
    f"{df['Tuoi'].mean():.2f}"
)

valid_goals = (
    df["Muc_tieu_tap_luyen"]
    .value_counts()
    .drop("Chưa xác định", errors="ignore")
)

top_goal = (
    valid_goals.idxmax()
    if not valid_goals.empty
    else "Không có"
)

col3.metric("Mục tiêu phổ biến nhất", top_goal)


# 6. Xem dữ liệu
with st.expander("Xem bảng dữ liệu và thông tin thiếu"):
    st.dataframe(df, use_container_width=True)

    st.write("Số giá trị thiếu theo cột:")
    st.write(df.isnull().sum())


# 7. Biểu đồ
st.subheader("Biểu đồ dữ liệu")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_age, ax_age = plt.subplots()

    df["Tuoi"].value_counts().sort_index().plot(
        kind="line",
        marker="o",
        ax=ax_age
    )

    ax_age.set_title("Phân bố độ tuổi")
    ax_age.set_xlabel("Tuổi")
    ax_age.set_ylabel("Số người")

    st.pyplot(fig_age)
    plt.close(fig_age)


with chart_col2:
    fig_sc, ax_sc = plt.subplots()

    ax_sc.scatter(
        df["Tuoi"],
        df["Tong_gio_tap_moi_tuan"],
        label="Dữ liệu thực tế"
    )

    ax_sc.set_title("Tuổi và thời gian tập luyện")
    ax_sc.set_xlabel("Tuổi")
    ax_sc.set_ylabel("Tổng giờ tập mỗi tuần")

    st.pyplot(fig_sc)
    plt.close(fig_sc)


# 8. Huấn luyện mô hình
st.subheader("Mô hình hồi quy tuyến tính")

feature_col = "Tuoi"
target_col = "Tong_gio_tap_moi_tuan"

X = df[[feature_col]]
y = df[target_col]

if len(df) < 2:
    st.warning("Cần ít nhất 2 mẫu dữ liệu để huấn luyện.")
    st.stop()


if st.button("Huấn luyện mô hình"):

    model = LinearRegression()
    model.fit(X, y)

    st.session_state["lr_model"] = model
    st.session_state["trained"] = True

    st.success("Mô hình đã huấn luyện thành công!")


# 9. Đánh giá mô hình
if st.button("Đánh giá mô hình"):

    if not st.session_state.get("trained", False):

        st.warning("Hãy huấn luyện mô hình trước!")

    else:

        model = st.session_state["lr_model"]

        y_pred = model.predict(X)

        st.markdown(
            f"**Phương trình hồi quy:** "
            f"`y = {model.coef_[0]:.4f}x + {model.intercept_:.4f}`"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "R² Score",
            f"{r2_score(y, y_pred):.4f}"
        )

        col2.metric(
            "MAE",
            f"{mean_absolute_error(y, y_pred):.4f}"
        )

        col3.metric(
            "MSE",
            f"{mean_squared_error(y, y_pred):.4f}"
        )


# 10. Dự đoán
st.subheader("Dự đoán tổng giờ tập mỗi tuần theo tuổi")

input_age = st.number_input(
    "Nhập độ tuổi",
    min_value=int(df["Tuoi"].min()),
    max_value=int(df["Tuoi"].max()),
    value=int(round(df["Tuoi"].mean())),
    step=1
)

if st.button("Dự đoán giờ tập"):

    if not st.session_state.get("trained", False):

        st.warning("Hãy huấn luyện mô hình trước!")

    else:

        model = st.session_state["lr_model"]

        input_data = pd.DataFrame({
            feature_col: [input_age]
        })

        pred_hours = model.predict(input_data)[0]

        st.success(
            f"Người {input_age} tuổi được dự đoán "
            f"tập khoảng {pred_hours:.2f} giờ/tuần."
        )
