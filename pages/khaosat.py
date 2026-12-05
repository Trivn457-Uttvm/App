
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from config import Config
from app import menu


# =========================================================
# 1. CẤU HÌNH TRANG
# =========================================================

st.set_page_config(
    page_title="Khảo sát & Trả lời",
    page_icon="📝",
    layout="wide"
)

menu()

st.title("📝 Khảo sát & Giải đáp 8 Câu hỏi Nghiên cứu")

st.write(
    "Tổng hợp kết quả phân tích từ tập dữ liệu "
    "Calisthenics Việt Nam."
)


# =========================================================
# 2. ĐỌC VÀ LÀM SẠCH DỮ LIỆU
# =========================================================

@st.cache_data
def load_clean_data():

    df = pd.read_csv(Config.TRAIN_PATH)

    required_columns = [
        "Tuoi",
        "Gioi_tinh",
        "Khu_vuc",
        "Kinh_nghiem_tap",
        "Muc_tieu_tap_luyen",
        "Tong_gio_tap_moi_tuan",
        "Tinh_trang_hoc_tap_lam_viec"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột dữ liệu: {missing_columns}"
        )

    # Chuyển dữ liệu số về dạng số
    df["Tuoi"] = pd.to_numeric(
        df["Tuoi"], errors="coerce"
    )

    df["Tong_gio_tap_moi_tuan"] = pd.to_numeric(
        df["Tong_gio_tap_moi_tuan"],
        errors="coerce"
    )

    # Loại bỏ các dòng thiếu dữ liệu quan trọng
    df = df.dropna(
        subset=[
            "Tuoi",
            "Tong_gio_tap_moi_tuan"
        ]
    )

    # Loại bỏ mục tiêu chưa xác định
    df = df[
        df["Muc_tieu_tap_luyen"] != "Chưa xác định"
    ]

    # Loại bỏ người dưới 18 tuổi đang đi làm
    df = df[
        ~(
            (df["Tuoi"] < 18) &
            (
                df["Tinh_trang_hoc_tap_lam_viec"]
                == "Đi làm"
            )
        )
    ]

    # Xử lý giá trị thiếu ở các cột phân loại
    category_columns = [
        "Gioi_tinh",
        "Khu_vuc",
        "Kinh_nghiem_tap",
        "Muc_tieu_tap_luyen",
        "Tinh_trang_hoc_tap_lam_viec"
    ]

    for col in category_columns:
        df[col] = df[col].fillna("Không xác định")

    return df.reset_index(drop=True)


# Đọc dữ liệu
try:
    df = load_clean_data()

except FileNotFoundError:
    st.error(
        f"Không tìm thấy file dữ liệu tại "
        f"`{Config.TRAIN_PATH}`."
    )
    st.stop()

except Exception as e:
    st.error(f"Lỗi dữ liệu: {e}")
    st.stop()


if df.empty:
    st.warning("Không có dữ liệu hợp lệ để phân tích.")
    st.stop()


# =========================================================
# 3. THÔNG TIN TỔNG QUAN
# =========================================================

st.info(
    f"📊 Dữ liệu phân tích gồm **{len(df)} mẫu** "
    "sau khi làm sạch."
)

st.divider()


# =========================================================
# PHẦN I: ĐẶC ĐIỂM NGƯỜI TẬP (CÂU 1 - 3)
# =========================================================

st.header("I. Đặc điểm người tập (Nhân khẩu học)")

col1, col2, col3 = st.columns(3)


# ---------------------------------------------------------
# CÂU 1: ĐỘ TUỔI PHỔ BIẾN
# ---------------------------------------------------------

with col1:

    st.subheader("1. Độ tuổi nào phổ biến nhất?")

    age_counts = df["Tuoi"].value_counts()

    top_age = age_counts.idxmax()
    top_age_count = age_counts.max()

    age_percentage = (
        top_age_count / len(df) * 100
    )

    st.metric(
        "Độ tuổi phổ biến nhất",
        f"{top_age:g} tuổi",
        delta=f"{top_age_count} người ({age_percentage:.1f}%)"
    )

    age_data = (
        age_counts
        .sort_index()
        .rename_axis("Tuổi")
        .reset_index(name="Số lượng")
    )

    fig1 = px.bar(
        age_data,
        x="Tuổi",
        y="Số lượng",
        title="Phân bố độ tuổi",
        height=280
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    st.caption(
        f"**Trả lời:** Độ tuổi {top_age:g} "
        f"xuất hiện nhiều nhất với {top_age_count} người. "
        f"Độ tuổi trung bình là {df['Tuoi'].mean():.1f}."
    )


# ---------------------------------------------------------
# CÂU 2: GIỚI TÍNH
# ---------------------------------------------------------

with col2:

    st.subheader("2. Giới tính nào chiếm tỷ lệ cao hơn?")

    gender_counts = df["Gioi_tinh"].value_counts()

    top_gender = gender_counts.idxmax()

    top_gender_count = gender_counts.max()

    gender_percentage = (
        top_gender_count / len(df) * 100
    )

    st.metric(
        "Giới tính chiếm tỷ lệ cao nhất",
        top_gender,
        delta=f"{gender_percentage:.1f}%"
    )

    fig2 = px.pie(
        values=gender_counts.values,
        names=gender_counts.index,
        hole=0.4,
        title="Tỷ lệ giới tính",
        height=280
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.caption(
        f"**Trả lời:** Nhóm {top_gender} chiếm tỷ lệ "
        f"cao nhất với {top_gender_count}/{len(df)} người."
    )


# ---------------------------------------------------------
# CÂU 3: KHU VỰC
# ---------------------------------------------------------

with col3:

    st.subheader("3. Khu vực nào có nhiều người tập nhất?")

    region_counts = df["Khu_vuc"].value_counts()

    top_region = region_counts.idxmax()

    top_region_count = region_counts.max()

    region_percentage = (
        top_region_count / len(df) * 100
    )

    st.metric(
        "Khu vực dẫn đầu",
        top_region,
        delta=f"{top_region_count} người ({region_percentage:.1f}%)"
    )

    region_data = (
        region_counts
        .rename_axis("Khu vực")
        .reset_index(name="Số người")
    )

    fig3 = px.bar(
        region_data,
        x="Khu vực",
        y="Số người",
        title="Số người tập theo khu vực",
        height=280
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.caption(
        f"**Trả lời:** Khu vực {top_region} "
        f"có số người tham gia nhiều nhất."
    )


st.divider()


# =========================================================
# PHẦN II: KINH NGHIỆM, MỤC TIÊU VÀ THỜI GIAN (CÂU 4 - 6)
# =========================================================

st.header("II. Thói quen, kinh nghiệm và mục tiêu tập luyện")

c4, c5 = st.columns(2)


# ---------------------------------------------------------
# CÂU 4: KINH NGHIỆM
# ---------------------------------------------------------

with c4:

    st.subheader("4. Người tập thường có kinh nghiệm bao lâu?")

    exp_counts = df["Kinh_nghiem_tap"].value_counts()

    top_exp = exp_counts.idxmax()

    top_exp_count = exp_counts.max()

    st.success(
        f"**Kinh nghiệm phổ biến nhất:** "
        f"{top_exp} ({top_exp_count} người)"
    )

    exp_data = (
        exp_counts
        .rename_axis("Kinh nghiệm")
        .reset_index(name="Số lượng")
    )

    fig4 = px.bar(
        exp_data,
        x="Kinh nghiệm",
        y="Số lượng",
        color="Kinh nghiệm",
        title="Phân bố kinh nghiệm tập luyện",
        height=320
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    st.caption(
        f"**Trả lời:** Mức kinh nghiệm {top_exp} "
        f"là phổ biến nhất trong tập dữ liệu."
    )


# ---------------------------------------------------------
# CÂU 5: MỤC TIÊU TẬP LUYỆN
# ---------------------------------------------------------

with c5:

    st.subheader("5. Mục tiêu tập luyện phổ biến nhất là gì?")

    goal_counts = df["Muc_tieu_tap_luyen"].value_counts()

    top_goal = goal_counts.idxmax()

    top_goal_count = goal_counts.max()

    st.success(
        f"**Mục tiêu hàng đầu:** "
        f"{top_goal} ({top_goal_count} người)"
    )

    goal_data = (
        goal_counts
        .rename_axis("Mục tiêu")
        .reset_index(name="Số lượng")
    )

    fig5 = px.bar(
        goal_data,
        x="Số lượng",
        y="Mục tiêu",
        orientation="h",
        color="Mục tiêu",
        title="Các mục tiêu tập luyện",
        height=320
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

    st.caption(
        f"**Trả lời:** {top_goal} "
        "là mục tiêu xuất hiện nhiều nhất."
    )


# ---------------------------------------------------------
# CÂU 6: THỜI GIAN TẬP MỖI TUẦN
# ---------------------------------------------------------

st.subheader("6. Người tập dành bao nhiêu giờ mỗi tuần?")

hours = df["Tong_gio_tap_moi_tuan"]

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Trung bình",
    f"{hours.mean():.2f} giờ"
)

m2.metric(
    "Trung vị",
    f"{hours.median():.2f} giờ"
)

m3.metric(
    "Cao nhất",
    f"{hours.max():.2f} giờ"
)

m4.metric(
    "Thấp nhất",
    f"{hours.min():.2f} giờ"
)

st.write(
    f"**Trả lời:** Trung bình mỗi người dành "
    f"**{hours.mean():.2f} giờ/tuần** để tập luyện. "
    f"Thời gian dao động từ {hours.min():.2f} "
    f"đến {hours.max():.2f} giờ/tuần."
)

# Biểu đồ phân bố thời gian
fig6 = px.histogram(
    df,
    x="Tong_gio_tap_moi_tuan",
    nbins=15,
    title="Phân bố tổng giờ tập mỗi tuần",
    labels={
        "Tong_gio_tap_moi_tuan": "Giờ tập mỗi tuần"
    }
)

st.plotly_chart(
    fig6,
    use_container_width=True
)


st.divider()


# =========================================================
# PHẦN III: TƯƠNG QUAN VÀ SO SÁNH NHÓM (CÂU 7 - 8)
# =========================================================

st.header("III. Phân tích tương quan chuyên sâu")

c7, c8 = st.columns(2)


# ---------------------------------------------------------
# CÂU 7: TUỔI VÀ THỜI GIAN TẬP
# ---------------------------------------------------------

with c7:

    st.subheader(
        "7. Độ tuổi có liên quan đến thời gian tập không?"
    )

    corr_val = df[
        "Tuoi"
    ].corr(
        df["Tong_gio_tap_moi_tuan"]
    )

    if pd.isna(corr_val):

        st.warning(
            "Không thể tính tương quan do dữ liệu không đủ biến thiên."
        )

    else:

        # Diễn giải hệ số tương quan
        if abs(corr_val) < 0.2:
            interp = "Rất yếu hoặc gần như không có"

        elif abs(corr_val) < 0.5:
            interp = "Yếu đến trung bình"

        else:
            interp = "Khá chặt chẽ"

        if corr_val > 0:
            direction = "thuận"

        elif corr_val < 0:
            direction = "nghịch"

        else:
            direction = "không có chiều rõ ràng"

        st.metric(
            "Hệ số tương quan Pearson (r)",
            f"{corr_val:.4f}",
            delta=f"Tương quan {direction}"
        )

        # Vẽ biểu đồ phân tán
        fig7 = px.scatter(
            df,
            x="Tuoi",
            y="Tong_gio_tap_moi_tuan",
            labels={
                "Tuoi": "Độ tuổi",
                "Tong_gio_tap_moi_tuan": "Giờ tập / tuần"
            },
            title="Tuổi và thời gian tập luyện",
            height=320
        )

        # Thêm đường xu hướng bằng numpy
        if df["Tuoi"].nunique() >= 2:

            line_x = np.linspace(
                df["Tuoi"].min(),
                df["Tuoi"].max(),
                100
            )

            coefficients = np.polyfit(
                df["Tuoi"],
                df["Tong_gio_tap_moi_tuan"],
                1
            )

            line_y = np.polyval(
                coefficients,
                line_x
            )

            fig7.add_scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name="Đường xu hướng"
            )

        st.plotly_chart(
            fig7,
            use_container_width=True
        )

        st.write(
            f"**Trả lời:** Hệ số tương quan "
            f"r = {corr_val:.4f}, cho thấy mối liên hệ "
            f"tuyến tính ở mức **{interp.lower()}** "
            f"({direction})."
        )

        st.caption(
            "Lưu ý: Tương quan không đồng nghĩa với quan hệ nhân quả."
        )


# ---------------------------------------------------------
# CÂU 8: TÌNH TRẠNG HỌC TẬP / LÀM VIỆC
# ---------------------------------------------------------

with c8:

    st.subheader(
        "8. Tình trạng học tập/làm việc có liên quan đến thời gian tập?"
    )

    status_group = (
        df.groupby(
            "Tinh_trang_hoc_tap_lam_viec"
        )["Tong_gio_tap_moi_tuan"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )

    status_group.columns = [
        "Tình trạng",
        "Số người",
        "Giờ tập TB",
        "Trung vị"
    ]

    top_status = status_group.loc[
        status_group["Giờ tập TB"].idxmax()
    ]

    st.metric(
        "Nhóm có thời gian tập trung bình cao nhất",
        top_status["Tình trạng"],
        delta=f"{top_status['Giờ tập TB']:.2f} giờ/tuần"
    )

    fig8 = px.box(
        df,
        x="Tinh_trang_hoc_tap_lam_viec",
        y="Tong_gio_tap_moi_tuan",
        color="Tinh_trang_hoc_tap_lam_viec",
        labels={
            "Tinh_trang_hoc_tap_lam_viec": "Tình trạng",
            "Tong_gio_tap_moi_tuan": "Giờ tập / tuần"
        },
        title="So sánh thời gian tập giữa các nhóm",
        height=320
    )

    st.plotly_chart(
        fig8,
        use_container_width=True
    )

    st.write(
        f"**Trả lời:** Nhóm "
        f"**{top_status['Tình trạng']}** "
        f"có thời gian tập trung bình cao nhất, "
        f"khoảng {top_status['Giờ tập TB']:.2f} giờ/tuần."
    )

    st.caption(
        "Đây là so sánh thống kê giữa các nhóm, "
        "không chứng minh tình trạng học tập/làm việc "
        "là nguyên nhân làm thay đổi thời gian tập."
    )


# =========================================================
# 4. KẾT LUẬN
# =========================================================

st.divider()

st.header("IV. Kết luận chung")

st.write(
    f"""
    Qua phân tích **{len(df)} mẫu dữ liệu**, có thể rút ra một số
    đặc điểm nổi bật:

    - Độ tuổi xuất hiện nhiều nhất: **{top_age:g} tuổi**.
    - Giới tính có số lượng cao nhất: **{top_gender}**.
    - Khu vực có số người tham gia nhiều nhất: **{top_region}**.
    - Kinh nghiệm tập phổ biến nhất: **{top_exp}**.
    - Mục tiêu tập luyện phổ biến nhất: **{top_goal}**.
    - Thời gian tập trung bình: **{hours.mean():.2f} giờ/tuần**.
    """

)

st.caption(
    "Kết quả phản ánh tập dữ liệu được sử dụng, "
    "không mặc nhiên đại diện cho toàn bộ người tập "
    "Calisthenics tại Việt Nam."
)
