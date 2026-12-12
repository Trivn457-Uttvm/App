import streamlit as st
from utils import setup_page, load_data, infobox, note, page_header

setup_page("Trang chủ", "🏠")
page_header(
    "BÁCH KHOA DỮ LIỆU · CALISTHENICS",
    "Calisthenics tại Việt Nam",
    "Một không gian tra cứu và khám phá dữ liệu khảo sát về người tập Calisthenics. "
    "Dự án trình bày đặc điểm người tham gia, thói quen tập luyện, các mối liên hệ thống kê "
    "và thử nghiệm mô hình dự đoán thời lượng tập mỗi tuần."
)

try:
    raw = load_data(clean=False)
    df = load_data(clean=True)
except Exception as exc:
    st.error(f"Không thể tải dữ liệu: {exc}")
    st.stop()

st.markdown("## Tổng quan")
a, b, c, d = st.columns(4)
a.metric("Bản ghi ban đầu", f"{len(raw):,}")
b.metric("Mẫu sau làm sạch", f"{len(df):,}")
c.metric("Tuổi trung bình", f"{df['Tuoi'].mean():.1f}" if len(df) else "—")
d.metric("Giờ tập TB/tuần", f"{df['Tong_gio_tap_moi_tuan'].mean():.2f}" if len(df) else "—")

left, right = st.columns([2.1, 1], gap="large")
with left:
    st.markdown("## Giới thiệu")
    st.write(
        "Calisthenics là hình thức rèn luyện thể lực sử dụng chủ yếu trọng lượng cơ thể "
        "làm lực cản. Bộ dữ liệu của dự án ghi nhận thông tin khảo sát như độ tuổi, giới tính, "
        "khu vực sinh sống, tình trạng học tập/làm việc, kinh nghiệm, mục tiêu và tổng số giờ tập mỗi tuần."
    )
    st.write(
        "Website được tổ chức theo dạng bài viết bách khoa: mỗi trang là một chủ đề độc lập, "
        "có phần dẫn nhập, mục lục, bảng số liệu, biểu đồ và ghi chú phương pháp."
    )
    st.markdown("## Mục lục")
    st.markdown("""
    1. [Phân tích dữ liệu](pages/phantichdulieu.py) — cấu trúc, làm sạch và thống kê mô tả.
    2. [Thư viện biểu đồ](pages/bieudo.py) — khám phá dữ liệu qua biểu đồ tương tác.
    3. [Mô hình dự đoán](pages/dudoan.py) — hồi quy tuyến tính đa biến và đánh giá.
    4. [8 câu hỏi nghiên cứu](pages/khaosat.py) — trả lời các câu hỏi từ dữ liệu khảo sát.
    """)
    st.markdown("## Phạm vi và giới hạn")
    st.write(
        "Các kết quả chỉ mô tả tập dữ liệu được cung cấp. Mẫu khảo sát không mặc nhiên "
        "đại diện cho toàn bộ cộng đồng Calisthenics tại Việt Nam; mối tương quan không "
        "đồng nghĩa với quan hệ nhân quả."
    )
with right:
    infobox([
        ("Chủ đề", "Thể thao · Dữ liệu"),
        ("Đối tượng", "Người tập Calisthenics"),
        ("Phạm vi", "Việt Nam"),
        ("Số biến", f"{raw.shape[1]}"),
        ("Số mẫu hợp lệ", f"{len(df)}"),
        ("Biến mục tiêu", "Giờ tập/tuần"),
    ], "Hồ sơ dự án")
    note("**Lưu ý dữ liệu:** Tệp CSV gốc không có hàng tiêu đề. Ứng dụng tự gán tên cột theo cấu trúc 9 trường đã dùng trong notebook.")

st.markdown('<div class="wiki-footer">Trang thông tin học tập · Xây dựng bằng Streamlit, Pandas, Plotly và Scikit-learn.</div>', unsafe_allow_html=True)
