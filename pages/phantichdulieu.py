import streamlit as st
import pandas as pd
import plotly.express as px
from utils import (
    setup_page, load_data, page_header, infobox, note, plotly_layout,
    train_model
)

setup_page("Phân tích dữ liệu", "📊")
page_header(
    "BÀI VIẾT · PHÂN TÍCH DỮ LIỆU",
    "Phân tích tập dữ liệu Calisthenics",
    "Trang này giới thiệu cấu trúc dữ liệu khảo sát, quy trình làm sạch, thống kê mô tả "
    "và hồi quy tuyến tính đơn biến giữa độ tuổi với tổng số giờ tập mỗi tuần."
)

st.markdown("## Mục lục")
st.markdown("""
- [1. Nguồn và cấu trúc dữ liệu](#nguon-du-lieu)
- [2. Quy trình làm sạch](#lam-sach)
- [3. Thống kê mô tả](#thong-ke)
- [4. Hồi quy tuyến tính đơn biến](#hoi-quy)
""")

try:
    raw = load_data(clean=False)
    df = load_data(clean=True)
except Exception as exc:
    st.error(f"Lỗi đọc dữ liệu: {exc}")
    st.stop()

st.markdown('<div id="nguon-du-lieu"></div>', unsafe_allow_html=True)
st.markdown("## 1. Nguồn và cấu trúc dữ liệu")
x1, x2, x3 = st.columns(3)
x1.metric("Số dòng gốc", f"{len(raw):,}")
x2.metric("Số biến", len(raw.columns))
x3.metric("Số dòng sau làm sạch", f"{len(df):,}")
with st.expander("Xem tên và kiểu dữ liệu các trường"):
    schema = pd.DataFrame({
        "Tên trường": raw.columns,
        "Kiểu dữ liệu": [str(raw[c].dtype) for c in raw.columns],
        "Số giá trị thiếu": [int(raw[c].isna().sum()) for c in raw.columns]
    })
    st.dataframe(schema, use_container_width=True, hide_index=True)
with st.expander("Xem dữ liệu gốc"):
    st.dataframe(raw, use_container_width=True, height=300)

st.markdown('<div id="lam-sach"></div>', unsafe_allow_html=True)
st.markdown("## 2. Quy trình làm sạch")
st.write("Ứng dụng áp dụng đúng các bước lọc đã trình bày trong notebook:")
st.markdown("""
1. Chuyển `Tuoi` và `Tong_gio_tap_moi_tuan` sang kiểu số.
2. Loại các dòng thiếu tuổi hoặc tổng số giờ tập.
3. Loại các dòng có mục tiêu tập luyện là **Chưa xác định**.
4. Loại trường hợp **dưới 18 tuổi** nhưng tình trạng được ghi là **Đi làm**.
5. Điền nhãn **Không xác định** cho các trường phân loại còn thiếu.
""")
infobox([
    ("Số dòng trước lọc", f"{len(raw):,}"),
    ("Số dòng sau lọc", f"{len(df):,}"),
    ("Số dòng bị loại", f"{len(raw)-len(df):,}"),
    ("Tỷ lệ giữ lại", f"{len(df)/len(raw)*100:.1f}%" if len(raw) else "—")
], "Tóm tắt tiền xử lý")

st.markdown("## 3. Thống kê mô tả")
m1,m2,m3,m4 = st.columns(4)
m1.metric("Tuổi trung bình", f"{df.Tuoi.mean():.2f}")
m2.metric("Giờ tập trung bình", f"{df.Tong_gio_tap_moi_tuan.mean():.2f}")
m3.metric("Trung vị giờ tập", f"{df.Tong_gio_tap_moi_tuan.median():.2f}")
m4.metric("Độ lệch chuẩn", f"{df.Tong_gio_tap_moi_tuan.std():.2f}")
c1,c2 = st.columns(2)
with c1:
    age = df["Tuoi"].value_counts().sort_index().rename_axis("Tuổi").reset_index(name="Số người")
    fig = px.bar(age, x="Tuổi", y="Số người", title="Phân bố độ tuổi")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)
with c2:
    goal = df["Muc_tieu_tap_luyen"].value_counts().rename_axis("Mục tiêu").reset_index(name="Số người")
    fig = px.pie(goal, names="Mục tiêu", values="Số người", hole=.42, title="Cơ cấu mục tiêu tập luyện")
    st.plotly_chart(plotly_layout(fig), use_container_width=True)
with st.expander("Bảng thống kê mô tả đầy đủ"):
    st.dataframe(df[["Tuoi","Tong_gio_tap_moi_tuan"]].describe().T, use_container_width=True)

st.markdown('<div id="hoi-quy"></div>', unsafe_allow_html=True)
st.markdown("## 4. Hồi quy tuyến tính đơn biến")
st.write("Mô hình ở trang này chỉ sử dụng **Tuổi** để ước lượng **Tổng giờ tập mỗi tuần**. Đây là mô hình đơn giản để khảo sát, khác với mô hình nhiều biến ở trang Dự đoán.")
if len(df) < 12 or df["Tuoi"].nunique() < 2:
    st.warning("Dữ liệu hiện tại chưa đủ mẫu hoặc độ biến thiên để huấn luyện và đánh giá mô hình.")
else:
    model, metrics, parts = train_model(df, features=["Tuoi"])
    X_train, X_test, y_train, y_test, pred = parts
    reg = model.named_steps["regressor"]
    st.code(f"y = {reg.coef_[0]:.4f} × Tuổi + {reg.intercept_:.4f}", language="text")
    r1,r2,r3 = st.columns(3)
    r1.metric("R² tập kiểm tra", f"{metrics['r2_test']:.4f}")
    r2.metric("MAE", f"{metrics['mae']:.4f} giờ")
    r3.metric("MSE", f"{metrics['mse']:.4f}")
    if metrics["r2_test"] < 0:
        note("**R² âm không phải lỗi hiển thị.** Trên tập kiểm tra, mô hình đang dự đoán kém hơn cách dùng giá trị trung bình của tập kiểm tra.")
    else:
        note("R² càng gần 1 thường cho thấy mô hình giải thích biến động của tập kiểm tra tốt hơn. Cần xem cùng MAE, MSE và bối cảnh dữ liệu.")
    result = pd.DataFrame({"Tuổi": X_test["Tuoi"].values, "Giờ tập thực tế": y_test.values, "Giờ tập dự đoán": pred})
    fig = px.scatter(result, x="Giờ tập thực tế", y="Giờ tập dự đoán", hover_data=["Tuổi"], title="So sánh giá trị thực tế và dự đoán")
    low = min(result["Giờ tập thực tế"].min(), result["Giờ tập dự đoán"].min())
    high = max(result["Giờ tập thực tế"].max(), result["Giờ tập dự đoán"].max())
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash", color="#777"))
    st.plotly_chart(plotly_layout(fig), use_container_width=True)
    st.caption("Chia dữ liệu huấn luyện/kiểm tra theo tỷ lệ 80/20, random_state=42. Điểm số có thể thay đổi khi dữ liệu thay đổi.")
note("**Giới hạn diễn giải:** Tuổi và thời gian tập có thể có tương quan thống kê, nhưng điều đó không chứng minh tuổi là nguyên nhân quyết định thời lượng tập.")
