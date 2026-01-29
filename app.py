import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
import string
import matplotlib.pyplot as plt

# ============================================
# 1. CẤU HÌNH & DATABASE
# ============================================
st.set_page_config(page_title="Hệ thống AI Giám sát Nội dung", page_icon="🛡️", layout="wide")

# Hàm kết nối và khởi tạo Database
def init_db():
    conn = sqlite3.connect('history.db')
    c = conn.cursor()
    # Tạo bảng lịch sử nếu chưa có
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            label TEXT,
            confidence REAL,
            timestamp DATETIME
        )
    ''')
    conn.commit()
    conn.close()

# Hàm lưu kết quả vào DB
def save_to_db(content, label, confidence):
    conn = sqlite3.connect('history.db')
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('INSERT INTO history (content, label, confidence, timestamp) VALUES (?, ?, ?, ?)',
              (content, label, confidence, timestamp))
    conn.commit()
    conn.close()

# Hàm tải lịch sử từ DB
def load_history():
    conn = sqlite3.connect('history.db')
    df = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)
    conn.close()
    return df

# Chạy khởi tạo DB ngay khi mở app
init_db()

# ============================================
# 2. CORE AI (NÂNG CẤP SVM)
# ============================================

@st.cache_resource
def load_and_train_model():
    # ==========================================
    # 1. BỘ DỮ LIỆU HUẤN LUYỆN (DATASET)
    # ==========================================
    
    # --- NHÓM 1: SẠCH (CLEAN - LABEL 0) ---
    # Bao gồm: Khen ngợi, Hỏi han, Giao tiếp, Chê văn minh
    clean_comments = [
        # Khen ngợi
        'Sản phẩm tuyệt vời, chất lượng tốt', 'Giao hàng nhanh, đóng gói cẩn thận',
        'Shop tư vấn nhiệt tình, sẽ ủng hộ tiếp', 'Hàng đẹp như hình, rất ưng ý',
        'Cảm ơn shop, hàng xịn lắm', 'Mọi người nên mua nhé, uy tín',
        'Giá cả hợp lý, nhân viên thân thiện', 'Dùng rất bền, đáng đồng tiền',
        'Giao hàng hơi chậm nhưng hàng đẹp', 'Shop trả lời tin nhắn nhanh',
        'Đóng gói chắc chắn, shipper vui tính', 'Màu sắc đẹp, vải mát',
        'Hàng chính hãng, check code ok', 'Sẽ giới thiệu cho bạn bè',
        'Tuyệt vời, 10 điểm cho chất lượng', 'Rất hài lòng về dịch vụ',
        
        # Giao tiếp đời thường & Hỏi han (QUAN TRỌNG ĐỂ TRÁNH NHẬN NHẦM)
        'Tớ và cậu cùng đi mua nhé', 'Mình thấy cái này ổn',
        'Bạn ơi cho mình hỏi chút', 'Anh em mình cùng xem',
        'Cái này dùng thế nào vậy ạ', 'Chào shop, chúc shop đắt hàng',
        'Alo shop ơi check inbox', 'Mình muốn đặt hàng số lượng lớn',
        'Tớ thích cái này lắm', 'Cậu mua cái này ở đâu thế',
        'Cho mình xin giá sản phẩm', 'Có ship hỏa tốc không ạ',
        'Shop ở đâu mình qua xem được không', 'Cảm ơn bạn đã tư vấn',
        'Ok chốt đơn nhé', 'Mình đã nhận được hàng rồi',
        
        # Chê văn minh / Góp ý (Không phải Toxic)
        'Hàng hơi mỏng so với tưởng tượng', 'Giao hàng chậm quá shop ơi',
        'Màu không giống trong ảnh lắm', 'Hơi thất vọng về chất lượng',
        'Giá này hơi đắt', 'Shop cần cải thiện khâu đóng gói',
        'Hộp bị móp méo khi giao', 'Không ưng ý lắm',
        'Size này hơi chật với mình', 'Chất liệu vải hơi nóng',
        'Nhắn tin shop không trả lời', 'Sản phẩm bình thường',
        'Tạm được, tiền nào của nấy', 'Dùng tạm ổn',
        'Không tốt như quảng cáo', 'Cần xem lại cách phục vụ',
        'Gửi sai màu rồi shop ơi', 'Đổi trả hàng thế nào ạ',
        'Hàng bị lỗi chỉ thừa nhiều', 'Chưa hài lòng lắm'
    ]

    # --- NHÓM 2: ĐỘC HẠI (TOXIC - LABEL 1) ---
    # Bao gồm: Chửi thề, Xúc phạm, Lừa đảo, Teencode
    toxic_comments = [
        # Chửi bới trực tiếp
        'Đồ ngu, bán hàng lừa đảo', 'Mày bị điên à, nói chuyện mất dạy',
        'Hàng như cái chợ, phí tiền', 'Biến đi, đừng để tao thấy mặt',
        'Chết đi, đồ vô văn hóa', 'Shop làm ăn bát nháo, cạch mặt',
        'Thằng chó, trả lại tiền cho bố', 'Cút xéo đi, đồ lừa đảo',
        'Sao mày dốt thế hả', 'Hàng lởm khởm', 'Treo đầu dê bán thịt chó',
        'Đồ bịp bợm, gian thương', 'Nhìn cái mặt hãm tài', 'Thứ rác rưởi',
        'Mày bị ảo giá à', 'Gian thương lừa lọc', 'Cả lò nhà mày',
        'Nói chuyện ngu như bò', 'Đồ ăn cháo đá bát', 'Súc vật',
        'Mẹ kiếp, giao sai hàng còn cãi cùn', 'Bố láo, mất dạy',
        'Thằng này bị ngáo à', 'Đồ thần kinh, dở hơi',
        'Phế vật, bán hàng không có tâm', 'Làm ăn như hạch',
        'Cái shop rẻ rách này', 'Lừa đảo trắng trợn',
        'Tao báo công an bắt mày', 'Đừng nghe nó lừa đấy',
        
        # Teencode & Từ lóng (Nâng cao)
        'Vcl bán hàng', 'Đm làm ăn như cc', 'Đéo mua nữa',
        'Shop lol', 'Như cdb', 'Vãi cả hàng',
        'Hàng pha ke (fake) lòi ra', 'Nhìn phèn vãi',
        'Chủ shop hãm l', 'Đồ óc chó', 'Trẩu tre',
        'Thứ con buôn thất đức', 'Lũ khốn nạn',
        'Mày câm mồm đi', 'Đập vỡ mặt mày giờ',
        'Thái độ lồi lõm', 'Hàng như shit',
        'Mày mù à mà giao sai màu', 'Đi chết đi',
        'Thứ vô học', 'Đồ bần tiện', 'Mày không có não à',
        'Cút mẹ mày đi', 'Đồ lừa đảo chuyên nghiệp',
        'Tẩy chay shop này', 'Bọn thất đức',
        'Tao phốt mày lên group', 'Đồ lươn lẹo',
        'Xạo chó vừa thôi', 'Nói phét không biết ngượng'
    ]

    # --- TỰ ĐỘNG GỘP DỮ LIỆU & GÁN NHÃN ---
    # Tạo DataFrame từ 2 list trên
    df_clean = pd.DataFrame({'comment': clean_comments, 'label': 0})
    df_toxic = pd.DataFrame({'comment': toxic_comments, 'label': 1})
    df = pd.concat([df_clean, df_toxic], ignore_index=True)

    # ==========================================
    # 2. TIỀN XỬ LÝ & HUẤN LUYỆN
    # ==========================================
    def pre_process(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return text
    
    df['clean_text'] = df['comment'].apply(pre_process)

    # Sử dụng SVM (LinearSVC) + CalibratedClassifierCV để có độ chính xác cao nhất
    # Lưu ý: Cần import CalibratedClassifierCV và LinearSVC ở đầu file
    svm_model = LinearSVC(dual=True, max_iter=10000)
    clf = CalibratedClassifierCV(svm_model) 
    
    model_pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), clf)
    model_pipeline.fit(df['clean_text'], df['label'])
    
    return model_pipeline, pre_process
    # --- NÂNG CẤP: DÙNG SVM (LinearSVC) ---
    # Vì SVM không có hàm predict_proba (tính %), ta phải bọc nó trong CalibratedClassifierCV
    svm_model = LinearSVC(dual=True, max_iter=10000)
    clf = CalibratedClassifierCV(svm_model) 
    
    model_pipeline = make_pipeline(TfidfVectorizer(), clf)
    model_pipeline.fit(df['clean_text'], df['label'])
    
    return model_pipeline, pre_process

model, pre_process_func = load_and_train_model()

# ============================================
# 3. GIAO DIỆN NGƯỜI DÙNG
# ============================================
st.title("🛡️ Hệ thống Phát hiện Độc hại v3.0 (SVM Core)")
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔍 Kiểm tra nội dung")
    user_input = st.text_area("Nhập bình luận:", height=100, placeholder="Nhập thử: shop làm ăn lừa đảo...")
    
    if st.button("PHÂN TÍCH NGAY", type="primary"):
        if user_input.strip():
            processed = pre_process_func(user_input)
            prediction = model.predict([processed])[0]
            proba = model.predict_proba([processed])[0]
            
            # Logic kết quả
            label_text = "Toxic (Độc hại)" if prediction == 1 else "Clean (An toàn)"
            confidence = proba[prediction] * 100
            
            # Lưu vào Database
            save_to_db(user_input, label_text, confidence)
            
            # Hiển thị
            if prediction == 1:
                st.error(f"❌ KẾT QUẢ: {label_text}")
                st.write(f"Độ tin cậy: **{confidence:.2f}%**")
                # Highlight từ khóa (Giữ logic cũ đơn giản)
                st.write("⚠️ Hệ thống phát hiện ngôn từ mang tính công kích.")
            else:
                st.success(f"✅ KẾT QUẢ: {label_text}")
                st.write(f"Độ tin cậy: **{confidence:.2f}%**")
                st.balloons()
        else:
            st.warning("Vui lòng nhập nội dung!")

with col2:
    st.subheader("📊 Thống kê Database")
    # Lấy dữ liệu từ DB để vẽ biểu đồ
    df_history = load_history()
    if not df_history.empty:
        count = df_history['label'].value_counts()
        st.write(f"Tổng số mẫu đã kiểm tra: **{len(df_history)}**")
        
        # Vẽ biểu đồ tròn
        fig, ax = plt.subplots(figsize=(3,3))
        ax.pie(count, labels=count.index, autopct='%1.1f%%', colors=['#ff9999','#66b3ff'])
        st.pyplot(fig)
    else:
        st.info("Chưa có dữ liệu thống kê.")

# ============================================
# 4. LỊCH SỬ KIỂM TRA (Lấy từ Database)
# ============================================
st.write("---")
st.subheader("🗄️ Lịch sử kiểm tra (Lưu trữ vĩnh viễn)")

df_view = load_history()
if not df_view.empty:
    st.dataframe(df_view[['timestamp', 'content', 'label', 'confidence']], use_container_width=True)
    
    # Nút xóa database (Dành cho demo)
    if st.button("🗑️ Xóa toàn bộ dữ liệu"):
        conn = sqlite3.connect('history.db')
        c = conn.cursor()
        c.execute("DELETE FROM history")
        conn.commit()
        conn.close()
        st.rerun()
else:
    st.caption("Danh sách trống.")

st.divider()
st.header("📢 Phản hồi từ người dùng (Feedback)")
st.caption("Danh sách các câu mà người dùng báo cáo là AI nhận diện sai.")

try:
    conn = sqlite3.connect('history.db')
    # Lấy dữ liệu từ bảng feedback
    df_feedback = pd.read_sql_query("SELECT * FROM feedback ORDER BY reported_at DESC", conn)
    conn.close()
    
    if not df_feedback.empty:
        st.dataframe(df_feedback, use_container_width=True)
        st.success(f"Đã nhận {len(df_feedback)} báo cáo sai từ người dùng.")
    else:
        st.info("Chưa có báo cáo nào.")
except Exception as e:
    st.warning("Chưa có dữ liệu phản hồi (Bảng feedback chưa được tạo). Hãy chạy Extension test thử trước!")
    
#streamlit run app.py