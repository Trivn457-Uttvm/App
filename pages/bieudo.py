import streamlit as st
import pandas as pd
import plotly.express as px
from config import Config
from app import menu

st.set_page_config(page_title="Biểu đồ trực quan", page_icon="📈", layout="wide")
menu()

st.title("📈 Trực quan hóa dữ liệu tập luyện Calisthenics")

@st.cache_data
def load_clean_data():
    df = pd.read_csv(Config.TRAIN_PATH)
    df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
    df = df[~((df["Tuoi"] < 18) & (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))]
    return df.reset_index(drop=True)

try:
    df = load_clean_data()
except FileNotFoundError:
    st.error(f"Không tìm thấy file dữ liệu tại `{Config.TRAIN_PATH}`.")
    st.stop()

# Bộ lọc tương tác trên giao diện
st.sidebar.header("Bộ lọc biểu đồ")
selected_region = st.sidebar.multiselect(
    "Chọn Khu vực:",
    options=df["Khu_vuc"].unique(),
    default=df["Khu_vuc"].unique()
)
df_filtered = df[df["Khu_vuc"].isin(selected_region)]

# Biểu đồ 1: Phân bố độ tuổi (Line chart như trong notebook)
st.subheader("1. Phân bố số người tập theo độ tuổi")
age_dist = df_filtered["Tuoi"].value_counts().sort_index().reset_index()
age_dist.columns = ["Tuoi", "So_nguoi"]

fig_age = px.line(
    age_dist,
    x="Tuoi",
    y="So_nguoi",
    markers=True,
    title="Phân bố độ tuổi người tham gia khảo sát",
    labels={"Tuoi": "Tuổi", "So_nguoi": "Số người"}
)
st.plotly_chart(fig_age, use_container_width=True)

# Biểu đồ 2 & 3: Mục tiêu tập luyện & Thời gian tập theo kinh nghiệm
col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Tỷ lệ mục tiêu tập luyện")
    fig_goal = px.pie(
        df_filtered,
        names="Muc_tieu_tap_luyen",
        title="Cơ cấu mục tiêu tập luyện",
        hole=0.35
    )
    st.plotly_chart(fig_goal, use_container_width=True)

with col2:
    st.subheader("3. Giờ tập trung bình theo kinh nghiệm")
    exp_avg = df_filtered.groupby("Kinh_nghiem_tap")["Tong_gio_tap_moi_tuan"].mean().reset_index()
    fig_exp = px.bar(
        exp_avg,
        x="Kinh_nghiem_tap",
        y="Tong_gio_tap_moi_tuan",
        color="Kinh_nghiem_tap",
        title="Số giờ tập trung bình/tuần theo thâm niên",
        labels={"Kinh_nghiem_tap": "Kinh nghiệm tập", "Tong_gio_tap_moi_tuan": "Giờ tập TB / tuần"}
    )
    st.plotly_chart(fig_exp, use_container_width=True)

# Biểu đồ 4: Scatter plot Tuổi vs Tổng giờ tập kèm đường xu hướng OLS (Hồi quy)
st.subheader("4. Mối quan hệ giữa Tuổi và Thời gian tập mỗi tuần")
fig_scatter = px.scatter(
    df_filtered,
    x="Tuoi",
    y="Tong_gio_tap_moi_tuan",
    color="Gioi_tinh",
    trendline="ols",
    title="Biểu đồ phân tán & đường hồi quy tuyến tính (Tuổi vs Giờ tập)",
    labels={"Tuoi": "Tuổi", "Tong_gio_tap_moi_tuan": "Tổng giờ tập mỗi tuần", "Gioi_tinh": "Giới tính"}
)
st.plotly_chart(fig_scatter, use_container_width=True)