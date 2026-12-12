import streamlit as st
import pandas as pd
import plotly.express as px
from utils import (
    setup_page, load_data, page_header, note, plotly_layout,
    train_model, FEATURES, CATEGORY_COLUMNS
)

setup_page("Mô hình dự đoán", "🤖")
page_header(
    "BÀI VIẾT · HỌC MÁY",
    "Dự đoán tổng số giờ tập mỗi tuần",
    "Thử nghiệm hồi quy tuyến tính đa biến với các đặc trưng nhân khẩu học và thói quen "
    "tập luyện. Mô hình được đánh giá trên tập kiểm tra tách riêng trước khi dùng để dự đoán."
)
try:
    df = load_data(clean=True)
except Exception as exc:
    st.error(f"Không thể tải dữ liệu: {exc}")
    st.stop()
st.markdown("## 1. Thiết lập mô hình")
st.write("**Biến đầu vào:** tuổi, giới tính, khu vực, tình trạng học tập/làm việc, kinh nghiệm và mục tiêu tập luyện.")
st.write("**Biến cần dự đoán:** tổng số giờ tập Calisthenics mỗi tuần.")
if len(df) < 12:
    st.error(f"Chỉ có {len(df)} mẫu hợp lệ. Cần tối thiểu 12 mẫu để huấn luyện.")
    st.stop()
try:
    model, metrics, parts = train_model(df, features=FEATURES)
except Exception as exc:
    st.error(f"Không thể huấn luyện mô hình: {exc}")
    st.stop()
X_train, X_test, y_train, y_test, pred = parts
st.markdown("## 2. Đánh giá mô hình")
st.caption(f"Tổng {len(df)} mẫu · Huấn luyện {len(X_train)} mẫu · Kiểm tra {len(X_test)} mẫu · random_state = 42.")
a,b,c = st.columns(3)
a.metric("R² tập kiểm tra", f"{metrics['r2_test']:.4f}")
b.metric("MAE", f"{metrics['mae']:.3f} giờ")
c.metric("MSE", f"{metrics['mse']:.3f}")
with st.expander("Giải thích các chỉ số"):
    st.write(f"R² tập huấn luyện: **{metrics['r2_train']:.4f}**.")
    st.write("R² = 1: dự đoán khớp hoàn hảo trên tập đánh giá. R² = 0: mô hình không tốt hơn dự đoán bằng trung bình của tập kiểm tra. R² âm: mô hình kém hơn mốc trung bình đó.")
    st.write("MAE là sai số tuyệt đối trung bình, cùng đơn vị giờ/tuần. MSE là trung bình bình phương sai số, nhạy hơn với sai số lớn.")
if metrics["r2_test"] < 0:
    st.warning("R² âm: đây là kết quả đánh giá hợp lệ, không được lấy trị tuyệt đối hoặc ép thành số dương.")
elif metrics["r2_test"] < .3:
    st.info("R² còn thấp; các biến đầu vào hiện tại giải thích được một phần hạn chế biến động thời lượng tập.")
else:
    st.success("Mô hình giải thích được một phần biến động trên tập kiểm tra. Vẫn cần xem xét sai số và giới hạn mẫu.")
result = pd.DataFrame({"Thực tế": y_test.values, "Dự đoán": pred})
fig = px.scatter(result, x="Thực tế", y="Dự đoán", title="Giá trị thực tế so với dự đoán")
lo = min(result.min().min(), 0)
hi = max(result.max().max(), 1)
fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="#777"))
st.plotly_chart(plotly_layout(fig), use_container_width=True)

st.markdown("## 3. Thử dự đoán")
st.write("Nhập một hồ sơ giả định. Các lựa chọn phân loại được lấy từ những giá trị có trong dữ liệu.")
with st.form("prediction_form"):
    col1,col2 = st.columns(2)
    with col1:
        age = st.number_input("Tuổi", min_value=10, max_value=80, value=int(round(df.Tuoi.median())))
        gender = st.selectbox("Giới tính", sorted(df.Gioi_tinh.unique()))
        region = st.selectbox("Khu vực", sorted(df.Khu_vuc.unique()))
    with col2:
        status = st.selectbox("Tình trạng học tập/làm việc", sorted(df.Tinh_trang_hoc_tap_lam_viec.unique()))
        experience = st.selectbox("Kinh nghiệm tập", sorted(df.Kinh_nghiem_tap.unique()))
        goal = st.selectbox("Mục tiêu tập luyện", sorted(df.Muc_tieu_tap_luyen.unique()))
    submitted = st.form_submit_button("Ước lượng số giờ tập", type="primary")
if submitted:
    sample = pd.DataFrame([{
        "Tuoi": age, "Gioi_tinh": gender, "Khu_vuc": region,
        "Tinh_trang_hoc_tap_lam_viec": status,
        "Kinh_nghiem_tap": experience, "Muc_tieu_tap_luyen": goal
    }])
    estimate = float(model.predict(sample)[0])
    st.metric("Kết quả ước lượng", f"{max(0, estimate):.2f} giờ/tuần")
    if estimate < 0:
        st.caption("Giá trị dự đoán thô của mô hình nhỏ hơn 0; giao diện hiển thị 0 vì thời lượng tập không thể âm.")
    st.caption("Đây là ước lượng thống kê từ dữ liệu khảo sát, không phải lời khuyên tập luyện hoặc kết quả chắc chắn.")
note("Không nên dùng kết quả mô hình để kết luận về một cá nhân. Chất lượng dự đoán phụ thuộc vào tính đại diện, độ lớn và chất lượng dữ liệu.")
