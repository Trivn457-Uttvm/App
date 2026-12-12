import streamlit as st
import pandas as pd
import plotly.express as px
from utils import setup_page, load_data, page_header, note, plotly_layout

setup_page("8 câu hỏi nghiên cứu", "📝")
page_header(
    "BÀI VIẾT · KẾT QUẢ KHẢO SÁT",
    "8 câu hỏi nghiên cứu về Calisthenics",
    "Phần này hệ thống hóa tám câu hỏi nghiên cứu đã đặt ra trong dự án, sử dụng cùng "
    "quy trình làm sạch dữ liệu và trình bày câu trả lời kèm số liệu, biểu đồ."
)
try:
    df = load_data(clean=True)
except Exception as exc:
    st.error(f"Không thể tải dữ liệu: {exc}")
    st.stop()
if df.empty:
    st.warning("Không có dữ liệu hợp lệ để phân tích.")
    st.stop()

st.markdown("## Mục lục")
st.markdown("""
**I. Đặc điểm người tập:** Câu 1–3 · **II. Thói quen tập luyện:** Câu 4–6 ·
**III. Mối liên hệ thống kê:** Câu 7–8
""")
st.caption(f"Cơ sở phân tích: {len(df)} bản ghi sau làm sạch.")

st.markdown("## I. Đặc điểm người tập")
c1,c2,c3 = st.columns(3)
age_counts = df.Tuoi.value_counts()
top_age, n_age = age_counts.idxmax(), age_counts.max()
with c1:
    st.markdown("### 1. Độ tuổi nào phổ biến nhất?")
    st.metric("Độ tuổi phổ biến", f"{top_age:g} tuổi", f"{n_age} người")
    age_data = age_counts.sort_index().rename_axis("Tuổi").reset_index(name="Số người")
    fig = px.bar(age_data, x="Tuổi", y="Số người", title="Phân bố độ tuổi")
    st.plotly_chart(plotly_layout(fig, 300), use_container_width=True)
    st.caption(f"Trả lời: {top_age:g} tuổi xuất hiện nhiều nhất; tuổi trung bình {df.Tuoi.mean():.1f}.")
with c2:
    st.markdown("### 2. Giới tính nào chiếm tỷ lệ cao hơn?")
    gender = df.Gioi_tinh.value_counts()
    top_gender = gender.idxmax()
    st.metric("Nhóm chiếm tỷ lệ cao nhất", top_gender, f"{gender.max()/len(df)*100:.1f}%")
    fig = px.pie(values=gender.values, names=gender.index, hole=.4, title="Tỷ lệ giới tính")
    st.plotly_chart(plotly_layout(fig, 300), use_container_width=True)
    st.caption(f"Trả lời: nhóm {top_gender} có số lượng cao nhất ({gender.max()}/{len(df)} người).")
with c3:
    st.markdown("### 3. Khu vực nào có nhiều người tập nhất?")
    region = df.Khu_vuc.value_counts()
    top_region = region.idxmax()
    st.metric("Khu vực dẫn đầu", top_region, f"{region.max()} người")
    fig = px.bar(region.rename_axis("Khu vực").reset_index(name="Số người"), x="Khu vực", y="Số người", title="Người tham gia theo khu vực")
    st.plotly_chart(plotly_layout(fig, 300), use_container_width=True)
    st.caption(f"Trả lời: {top_region} có số người tham gia nhiều nhất.")

st.markdown("## II. Thói quen, kinh nghiệm và mục tiêu")
c4,c5 = st.columns(2)
with c4:
    st.markdown("### 4. Người tập thường có kinh nghiệm bao lâu?")
    exp = df.Kinh_nghiem_tap.value_counts()
    top_exp = exp.idxmax()
    st.metric("Mức kinh nghiệm phổ biến", top_exp, f"{exp.max()} người")
    fig = px.bar(exp.rename_axis("Kinh nghiệm").reset_index(name="Số người"), x="Kinh nghiệm", y="Số người", title="Phân bố kinh nghiệm")
    st.plotly_chart(plotly_layout(fig, 320), use_container_width=True)
    st.caption(f"Trả lời: {top_exp} là mức kinh nghiệm xuất hiện nhiều nhất.")
with c5:
    st.markdown("### 5. Mục tiêu tập luyện phổ biến nhất?")
    goal = df.Muc_tieu_tap_luyen.value_counts()
    top_goal = goal.idxmax()
    st.metric("Mục tiêu hàng đầu", top_goal, f"{goal.max()} người")
    fig = px.bar(goal.rename_axis("Mục tiêu").reset_index(name="Số người"), x="Số người", y="Mục tiêu", orientation="h", title="Mục tiêu tập luyện")
    st.plotly_chart(plotly_layout(fig, 320), use_container_width=True)
    st.caption(f"Trả lời: {top_goal} xuất hiện nhiều nhất.")
st.markdown("### 6. Người tập dành bao nhiêu giờ mỗi tuần?")
hours = df.Tong_gio_tap_moi_tuan
a,b,c,d = st.columns(4)
a.metric("Trung bình", f"{hours.mean():.2f} giờ")
b.metric("Trung vị", f"{hours.median():.2f} giờ")
c.metric("Cao nhất", f"{hours.max():.2f} giờ")
d.metric("Thấp nhất", f"{hours.min():.2f} giờ")
fig = px.histogram(df, x="Tong_gio_tap_moi_tuan", nbins=15, title="Phân bố tổng giờ tập mỗi tuần")
st.plotly_chart(plotly_layout(fig), use_container_width=True)
st.caption(f"Trả lời: thời gian tập trung bình là {hours.mean():.2f} giờ/tuần.")

st.markdown("## III. Tương quan và so sánh nhóm")
c7,c8 = st.columns(2)
with c7:
    st.markdown("### 7. Độ tuổi có liên quan đến thời gian tập không?")
    corr = df.Tuoi.corr(df.Tong_gio_tap_moi_tuan)
    st.metric("Tương quan Pearson (r)", f"{corr:.4f}" if pd.notna(corr) else "Không xác định")
    fig = px.scatter(df, x="Tuoi", y="Tong_gio_tap_moi_tuan", labels={"Tuoi":"Tuổi","Tong_gio_tap_moi_tuan":"Giờ tập/tuần"}, title="Tuổi và thời gian tập")
    st.plotly_chart(plotly_layout(fig, 320), use_container_width=True)
    if pd.notna(corr):
        strength = "rất yếu/gần như không có" if abs(corr)<.2 else "yếu đến trung bình" if abs(corr)<.5 else "khá chặt chẽ"
        direction = "thuận" if corr>0 else "nghịch" if corr<0 else "không có chiều rõ ràng"
        st.caption(f"Trả lời: mối liên hệ tuyến tính ở mức {strength}, tương quan {direction}.")
with c8:
    st.markdown("### 8. Tình trạng học tập/làm việc có liên quan đến thời gian tập?")
    status = df.groupby("Tinh_trang_hoc_tap_lam_viec", as_index=False).agg(
        So_nguoi=("Tong_gio_tap_moi_tuan","count"),
        Gio_TB=("Tong_gio_tap_moi_tuan","mean")
    )
    best = status.loc[status.Gio_TB.idxmax()]
    st.metric("Nhóm có giờ tập TB cao nhất", best["Tinh_trang_hoc_tap_lam_viec"], f"{best.Gio_TB:.2f} giờ/tuần")
    fig = px.box(df, x="Tinh_trang_hoc_tap_lam_viec", y="Tong_gio_tap_moi_tuan",
                 labels={"Tinh_trang_hoc_tap_lam_viec":"Tình trạng","Tong_gio_tap_moi_tuan":"Giờ tập/tuần"},
                 title="So sánh thời gian tập giữa các nhóm")
    st.plotly_chart(plotly_layout(fig, 320), use_container_width=True)
    st.caption(f"Trả lời: nhóm {best['Tinh_trang_hoc_tap_lam_viec']} có thời gian tập trung bình cao nhất.")
note("**Kết luận phương pháp:** Các câu trả lời phản ánh mẫu khảo sát sau làm sạch. Tương quan và khác biệt trung bình giữa các nhóm không chứng minh quan hệ nhân quả, cũng không đại diện mặc nhiên cho toàn bộ người tập tại Việt Nam.")
