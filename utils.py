from pathlib import Path
import math
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "test.csv"

COLUMNS = [
    "Ma_nguoi_tap", "Tuoi", "Gioi_tinh", "Khu_vuc", "Tinh_thanh",
    "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap",
    "Tong_gio_tap_moi_tuan", "Muc_tieu_tap_luyen"
]
NUMERIC_COLUMNS = ["Tuoi", "Tong_gio_tap_moi_tuan"]
CATEGORY_COLUMNS = [
    "Gioi_tinh", "Khu_vuc", "Tinh_thanh",
    "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap", "Muc_tieu_tap_luyen"
]
FEATURES = [
    "Tuoi", "Gioi_tinh", "Khu_vuc",
    "Tinh_trang_hoc_tap_lam_viec", "Kinh_nghiem_tap", "Muc_tieu_tap_luyen"
]
TARGET = "Tong_gio_tap_moi_tuan"

@st.cache_data
def load_raw_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATA_PATH}. Hãy đặt test.csv trong thư mục data/."
        )
    # Tệp khảo sát được cung cấp không có hàng tiêu đề.
    raw = pd.read_csv(DATA_PATH, header=None)
    if raw.shape[1] != len(COLUMNS):
        # Hỗ trợ thêm trường hợp CSV đã có tiêu đề đúng.
        headed = pd.read_csv(DATA_PATH)
        if set(COLUMNS).issubset(headed.columns):
            raw = headed[COLUMNS].copy()
        else:
            raise ValueError(
                f"CSV cần có {len(COLUMNS)} cột theo cấu trúc khảo sát; "
                f"hiện phát hiện {raw.shape[1]} cột."
            )
    else:
        raw.columns = COLUMNS
        # Phòng trường hợp dữ liệu được bổ sung tiêu đề về sau.
        if str(raw.iloc[0, 0]).strip() == "Ma_nguoi_tap":
            raw = raw.iloc[1:].reset_index(drop=True)

    for col in NUMERIC_COLUMNS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    return raw

@st.cache_data
def load_data(clean=True):
    df = load_raw_data().copy()
    df = df.dropna(subset=["Tuoi", TARGET])
    for col in CATEGORY_COLUMNS:
        df[col] = df[col].fillna("Không xác định").astype(str).str.strip()
    if clean:
        df = df[df["Muc_tieu_tap_luyen"] != "Chưa xác định"]
        df = df[~((df["Tuoi"] < 18) &
                  (df["Tinh_trang_hoc_tap_lam_viec"] == "Đi làm"))]
    return df.reset_index(drop=True)

def wiki_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@500;600;700&display=swap');
    :root { --wiki-blue:#3366cc; --wiki-ink:#202122; --wiki-muted:#54595d; --wiki-border:#a7d7f9; }
    html, body, [class*="css"] { font-family: Inter, Arial, sans-serif; color:var(--wiki-ink); }
    .stApp { background:#f8f9fa; }
    [data-testid="stHeader"] { background:rgba(248,249,250,.92); }
    [data-testid="stSidebar"] { background:#f8f9fa; border-right:1px solid #c8ccd1; }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
    h1,h2,h3 { font-family:'Source Serif 4',Georgia,serif !important; color:#202122 !important; }
    h1 { font-size:2.15rem !important; border-bottom:1px solid #a2a9b1; padding-bottom:.45rem; }
    h2 { font-size:1.55rem !important; border-bottom:1px solid #eaecf0; padding-bottom:.3rem; margin-top:1.5rem !important; }
    h3 { font-size:1.18rem !important; }
    p, li { line-height:1.68; }
    .wiki-kicker { color:#54595d; font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
    .wiki-lead { font-size:1.03rem; line-height:1.75; color:#404244; max-width:900px; }
    .wiki-infobox { background:#f8f9fa; border:1px solid #a2a9b1; border-top:4px solid #3366cc; padding:1rem 1.05rem; border-radius:3px; }
    .wiki-infobox-title { font-family:'Source Serif 4',Georgia,serif; font-weight:700; font-size:1.08rem; margin-bottom:.55rem; }
    .wiki-infobox-row { display:flex; justify-content:space-between; gap:1rem; border-top:1px solid #eaecf0; padding:.42rem 0; font-size:.88rem; }
    .wiki-infobox-row span:first-child { color:#54595d; }
    .wiki-note { background:#f1f4f8; border-left:4px solid #72777d; padding:.75rem 1rem; border-radius:2px; margin:.8rem 0; }
    .wiki-nav-title { font-family:'Source Serif 4',Georgia,serif; font-size:1.15rem; font-weight:700; margin:.1rem 0 .4rem; }
    .wiki-small { color:#54595d; font-size:.82rem; }
    .wiki-footer { border-top:1px solid #c8ccd1; margin-top:2.2rem; padding-top:.8rem; color:#72777d; font-size:.78rem; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #eaecf0; padding:.8rem 1rem; border-radius:4px; }
    div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #eaecf0; border-radius:4px; padding:.35rem; }
    .stButton>button, .stFormSubmitButton>button { border-radius:3px; }
    a { color:#3366cc !important; }
    </style>
    """, unsafe_allow_html=True)

def setup_page(title, icon="📚"):
    st.set_page_config(page_title=f"{title} | Calisthenics Wiki", page_icon=icon, layout="wide")
    wiki_css()
    sidebar()

def sidebar():
    with st.sidebar:
        st.markdown('<div class="wiki-kicker">Dự án dữ liệu</div>', unsafe_allow_html=True)
        st.markdown("## Calisthenics Wiki")
        st.caption("Bách khoa dữ liệu tập luyện")
        st.divider()
        st.page_link("app.py", label="Trang chủ", icon="🏠")
        st.page_link("pages/phantichdulieu.py", label="Phân tích dữ liệu", icon="📊")
        st.page_link("pages/bieudo.py", label="Thư viện biểu đồ", icon="📈")
        st.page_link("pages/dudoan.py", label="Mô hình dự đoán", icon="🤖")
        st.page_link("pages/khaosat.py", label="8 câu hỏi nghiên cứu", icon="📝")
        st.divider()
        st.markdown("**Trong bài viết**")
        st.caption("Dữ liệu • Phân tích • Trực quan hóa • Dự đoán")
        st.markdown('<div class="wiki-small">Phiên bản học tập · Streamlit</div>', unsafe_allow_html=True)

def page_header(section, title, lead):
    st.markdown(f'<div class="wiki-kicker">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="wiki-lead">{lead}</div>', unsafe_allow_html=True)

def infobox(rows, title="Thông tin nhanh"):
    body = "".join(
        f'<div class="wiki-infobox-row"><span>{k}</span><strong>{v}</strong></div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="wiki-infobox"><div class="wiki-infobox-title">{title}</div>{body}</div>',
        unsafe_allow_html=True
    )

def note(text):
    st.markdown(f'<div class="wiki-note">{text}</div>', unsafe_allow_html=True)

def plotly_layout(fig, height=390):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=20,r=20,t=55,b=35),
        font=dict(family="Inter, Arial", color="#202122"),
        title=dict(x=0.02, xanchor="left", font=dict(size=17)),
        legend_title_text=""
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#eaecf0", zeroline=False)
    return fig

def train_model(df, features=None, target=TARGET, test_size=0.2):
    features = features or FEATURES
    if len(df) < 12:
        raise ValueError("Cần tối thiểu 12 mẫu hợp lệ để chia dữ liệu và đánh giá mô hình.")
    X, y = df[features].copy(), df[target].copy()
    categorical = [c for c in features if c in CATEGORY_COLUMNS]
    preprocessor = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough"
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    test_count = max(2, math.ceil(len(df) * test_size))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_count, random_state=42
    )
    model.fit(X_train, y_train)
    pred_test = model.predict(X_test)
    pred_train = model.predict(X_train)
    metrics = {
        "r2_test": r2_score(y_test, pred_test) if len(y_test) >= 2 else float("nan"),
        "r2_train": r2_score(y_train, pred_train) if len(y_train) >= 2 else float("nan"),
        "mae": mean_absolute_error(y_test, pred_test),
        "mse": mean_squared_error(y_test, pred_test),
    }
    return model, metrics, (X_train, X_test, y_train, y_test, pred_test)
