import os
import streamlit as st

from config import Config


def menu():
    st.sidebar.page_link("app.py", label="Home Page")
    st.sidebar.page_link("pages/phantichdulieu.py", label="Phân tích tập dữ liệu")
    st.sidebar.page_link("pages/bieudo.py", label="Thêm dữ liệu dự đoán")
    st.sidebar.page_link("pages/dudoan.py", label="Phân tích dự đoán")
    st.sidebar.page_link("pages/khaosat.py", label="Khảo sát")


if __name__ == "__main__":
    st.set_page_config(
        page_title="Lettuce Multipage Tracker",
        layout="centered",
        page_icon="👋",
    )

    st.title("Calisthenics workout in VietNam")
    st.header("Chức năng")
    st.markdown("""
    1. Xem phân tích tập dữ liệu số người tập ở Việt Nam
    2. Xem biểu đồ
    3. Sử dụng AI để dự đoán tổng số giờ tập dựa trên các ý tố.
    """)
    
    st.subheader("Credits")
    st.markdown(

        """
        Ứng dựng được xây dựng với [streamlit](https://streamlit.io) và [Plotly](https://plotly.com/).
        

        """
    )


    menu()
