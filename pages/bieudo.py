import streamlit as st
import pandas as pd
import plotly.express as px
from utils import setup_page, load_data, page_header, plotly_layout, note

setup_page("Thư viện biểu đồ", "📈")
page_header(
    "BÀI VIẾT · TRỰC QUAN HÓA",
    "Thư viện biểu đồ tập luyện",
    "Khám phá phân bố độ tuổi, giới tính, khu vực, mục tiêu và thời lượng tập luyện. "
    "Các bộ lọc cho phép quan sát từng khu vực hoặc nhóm tuổi."
)
try:
    df = load_data(clean=True)
except Exception as exc:
    st.error(f"Không thể tải dữ liệu: {exc}")
    st.stop()
if df.empty:
    st.warning("Không có dữ liệu hợp lệ.")
    st.stop()

st.markdown("## Bộ lọc dữ liệu")
f1,f2 = st.columns(2)
regions = sorted(df["Khu_vuc"].dropna().unique().tolist())
selected_regions = f1.multiselect("Khu vực", regions, default=regions)
age_min, age_max = int(df.Tuoi.min()), int(df.Tuoi.max())
age_range = f2.slider("Khoảng tuổi", age_min, age_max, (age_min, age_max))
filtered = df[df["Khu_vuc"].isin(selected_regions) & df["Tuoi"].between(*age_range)]
if filtered.empty:
    st.info("Không có bản ghi phù hợp với bộ lọc.")
    st.stop()

m1,m2,m3 = st.columns(3)
m1.metric("Số mẫu đang xem", len(filtered))
m2.metric("Tuổi trung bình", f"{filtered.Tuoi.mean():.1f}")
m3.metric("Giờ tập TB/tuần", f"{filtered.Tong_gio_tap_moi_tuan.mean():.2f}")

st.markdown("## 1. Phân bố nhân khẩu học")
c1,c2 = st.columns(2)
with c1:
    age = filtered["Tuoi"].value_counts().sort_index().rename_axis("Tuổi").reset_index(name="Số người")
    fig = px.line(age, x="Tuổi", y="Số người", markers=True, title="Số người tham gia theo độ tuổi")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)
with c2:
    gender = filtered["Gioi_tinh"].value_counts().rename_axis("Giới tính").reset_index(name="Số người")
    fig = px.pie(gender, names="Giới tính", values="Số người", hole=.4, title="Cơ cấu giới tính")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)

st.markdown("## 2. Khu vực và mục tiêu tập luyện")
c1,c2 = st.columns(2)
with c1:
    region = filtered["Khu_vuc"].value_counts().rename_axis("Khu vực").reset_index(name="Số người")
    fig = px.bar(region, x="Khu vực", y="Số người", color="Khu vực", title="Số người theo khu vực")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)
with c2:
    goal = filtered["Muc_tieu_tap_luyen"].value_counts().rename_axis("Mục tiêu").reset_index(name="Số người")
    fig = px.bar(goal, x="Số người", y="Mục tiêu", orientation="h", color="Mục tiêu", title="Mục tiêu tập luyện")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)

st.markdown("## 3. Kinh nghiệm và thời lượng tập")
st.markdown("## 3. Kinh nghiệm và thời lượng tập")

c1, c2 = st.columns(2)

with c1:
    # Tính số giờ tập trung bình theo kinh nghiệm
    exp = (
        filtered.groupby("Kinh_nghiem_tap", as_index=False)
        ["Tong_gio_tap_moi_tuan"]
        .mean()
    )

    # Sắp xếp từ cao xuống thấp
    exp = exp.sort_values(
        "Tong_gio_tap_moi_tuan",
        ascending=False
    )

    # Tạo biểu đồ
    fig = px.bar(
        exp,
        x="Kinh_nghiem_tap",
        y="Tong_gio_tap_moi_tuan",
        color="Kinh_nghiem_tap",
        labels={
            "Kinh_nghiem_tap": "Kinh nghiệm",
            "Tong_gio_tap_moi_tuan": "Giờ/tuần"
        },
        title="Giờ tập trung bình theo kinh nghiệm"
    )

    st.plotly_chart(
        plotly_layout(fig),
        use_container_width=True
    )

st.markdown("## 4. Mối liên hệ giữa tuổi và thời gian tập")
fig = px.scatter(filtered, x="Tuoi", y="Tong_gio_tap_moi_tuan", color="Gioi_tinh",
                 hover_data=["Khu_vuc","Kinh_nghiem_tap"],
                 labels={"Tuoi":"Tuổi","Tong_gio_tap_moi_tuan":"Giờ tập/tuần","Gioi_tinh":"Giới tính"},
                 title="Tuổi và tổng thời gian tập mỗi tuần")
st.plotly_chart(plotly_layout(fig, 440), use_container_width=True)
corr = filtered["Tuoi"].corr(filtered["Tong_gio_tap_moi_tuan"])
st.write(f"Hệ số tương quan Pearson giữa tuổi và giờ tập: **{corr:.4f}**." if pd.notna(corr) else "Không đủ biến thiên để tính tương quan.")
note("Bộ lọc chỉ thay đổi tập con đang hiển thị. Các biểu đồ mô tả dữ liệu khảo sát, không chứng minh quan hệ nhân quả.")
