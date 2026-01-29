# api.py - PHIÊN BẢN FINAL (DATASET KHỦNG + HISTORY + FEEDBACK)
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import string
import sqlite3
import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CẤU HÌNH DATABASE (TỰ ĐỘNG TẠO CẢ 2 BẢNG) ---
DB_NAME = "history.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    
    # 1. Tạo bảng Lịch sử (History)
    c.execute('''CREATE TABLE IF NOT EXISTS history 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  timestamp TEXT, 
                  content TEXT, 
                  label TEXT, 
                  confidence REAL)''')
                  
    # 2. Tạo bảng Phản hồi (Feedback) - ĐÂY LÀ CÁI BẠN ĐANG THIẾU
    c.execute('''CREATE TABLE IF NOT EXISTS feedback 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  text TEXT, 
                  prediction TEXT, 
                  reported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    conn.commit()
    conn.close()

init_db() # Chạy ngay lập tức để tạo file history.db

# --- BỘ DỮ LIỆU TITAN MAX (GIỮ NGUYÊN TRÍ TUỆ CỦA BẠN) ---
TOXIC_KEYWORDS = [



    # -- Chửi thề & Biến thể (Teencode) --



    'ngu', 'chó', 'điên', 'cút', 'biến', 'lừa đảo', 'bố láo', 'mất dạy',



    'súc vật', 'óc chó', 'khốn nạn', 'gian thương', 'bịp', 'đểu', 'hãm',



    'chết', 'giết', 'đập', 'mù', 'câm', 'phốt', 'đánh', 'ngáo', 'dốt',



    'thối', 'cặn bã', 'rác', 'xàm', 'láo', 'nhục', 'đần', 'cứt', 'đĩ',



    'cave', 'phò', 'bitch', 'fuck', 'shit', 'thần kinh', 'bệnh hoạn',



    'vcl', 'vcc', 'vc', 'vl', 'vlon', 'đm', 'đkm', 'dkm', 'đcm', 'dcm', 



    'cc', 'clgt', 'đéo', 'đ.m', 'vãi', 'đmn', 'cmm', 'kẹc', 'lìn', 'đjt', 



    'loz', 'lol', 'dm', 'đmm', 'cl', 'ml', 'sm', 'sml', 'tml', 'cmn', 



    'đzq', 'đách', 'éo', 'dell', 'dbrr', 'óc bò', 'óc lợn', 'não tàn',



    'thiểu năng', 'bại não', 'mặt l', 'mặt lồn', 'lồn', 'cu', 'cặc', 'dái',



    'ăn cứt', 'bốc cứt', 'liếm gót', 'nô lệ', 'bợ đít', ' bú liếm'



]







# ==============================================================================



# 2. DỮ LIỆU HUẤN LUYỆN (TRAINING DATA) - QUY MÔ LỚN



# ==============================================================================



def train_model():



    # === NHÓM 1: SẠCH (CLEAN - AN TOÀN) ===



    clean_comments = [



        # -- Khen ngợi & Tích cực --



        'Sản phẩm tuyệt vời', 'Giao hàng siêu nhanh', 'Shop tư vấn nhiệt tình',



        'Cảm ơn shop nhiều', 'Uy tín lắm mọi người ơi', 'Nhân viên thân thiện',



        'Đáng đồng tiền bát gạo', 'Chất lượng khỏi bàn', '10 điểm', 'Quá ưng',



        'Hàng chuẩn auth', 'Dùng thích lắm', 'Mịn màng', 'Thơm phức', 'Sạch sẽ',



        'Đóng gói kỹ', 'Giao đúng hẹn', 'Shipper lễ phép', 'Sẽ quay lại mua',



        'Đỉnh kout', 'Xịn xò', 'Hết nước chấm', 'Tuyệt cú mèo', 'Xuất sắc',



        'Yêu shop', 'Chúc shop đắt hàng', 'Mọi người nên mua nhé', 'Rất hài lòng',







        # -- Góp ý / Tranh luận (Gay gắt nhưng KHÔNG chửi thề) --



        'Sẽ hay hơn nếu tác giả không rush end', 'Đoạn kết hơi vội',



        'Truyện hay nhưng ra chap chậm', 'Nếu tg sửa lại đoạn này thì tốt',



        'Góp ý xíu là main hơi phế lúc đầu', 'Cốt truyện ổn áp', 'Kết thúc hụt hẫng',



        'Mình nghĩ nên buff cho nhân vật chính', 'Rush end chán quá',



        'Tg ko nên làm thế', 'Drop truyện rồi à', 'Spoil tí đi ad',



        'Bài viết chưa sâu sắc lắm', 'Quan điểm này mình không đồng tình',



        'Bạn nói sai rồi', 'Cần kiểm chứng lại thông tin', 'Hơi thất vọng về nội dung',



        'Phim này kén người xem', 'Diễn xuất chưa tới', 'Kịch bản còn sạn',







        # -- Game / Công nghệ (Từ ngữ mạnh nhưng đúng ngữ cảnh) --



        'Game này cày cuốc hơi mệt', 'Con boss này khó đánh quá',



        'Phải giết boss mới qua màn được', 'Đánh quái rớt đồ ngon',



        'Main bá đạo vãi', 'Truyện cuốn vãi', 'Art đẹp vãi', 'Skill đẹp vãi',



        'Máy này cấu hình khủng', 'Chơi game mượt', 'Leo rank căng thẳng',



        'Gank team đi bạn', 'Support tốt', 'Ad carry team', 'Tank trâu bò',



        'Đấm phát chết luôn', 'Headshot đỉnh cao', 'Combo đẹp mắt',







        # -- Giao tiếp đời thường & Tiếng lóng tích cực --



        'Cùng đi học nhé', 'Đi học vui vẻ', 'Hôm nay đi làm sớm',



        'Đi dạo phố đi', 'Chúng mình cùng đi ăn', 'Đi ngủ sớm thôi',



        'Tớ và cậu', 'Anh em mình', 'Mày đùa tao à', 'Cậu đang làm gì đấy',



        'Hôm nay trời đẹp nhỉ', 'Ăn cơm chưa bạn', 'Lâu rồi không gặp',



        'Chết cười với ông này', 'Buồn cười muốn chết', 'Cười ỉa', 



        'Mày giỏi vãi', 'Đẹp vãi chưởng', 'Ngon vãi', 'Yêu vãi',



        'Thèm ăn vãi', 'Giết thời gian', 'Làm việc bán sống bán chết',



        'Bạn thân', 'Bạn bè', 'Người yêu', 'Gia đình', 'Bố mẹ',



        'Trời đánh tránh bữa ăn', 'Mệt muốn chết', 'Đói vãi',







        # -- Mua bán & Hỏi đáp --



        'Giá bao nhiêu vậy', 'Có ship COD không', 'Check inbox mình nhé',



        'Hàng hơi mỏng', 'Giao chậm quá shop ơi', 'Màu không giống ảnh lắm',



        'Cái này dùng thế nào', 'Còn hàng không shop', 'Cho mình xin giá sỉ',



        'Đổi trả thế nào', 'Bảo hành ở đâu', 'Size này vừa không',



        'Tư vấn size giúp mình', 'Có ảnh thật không', 'Freeship không shop',



        'Hàng order hay có sẵn', 'Bao lâu thì nhận được', 'Shop ở đâu thế'



    ]



    



    # === NHÓM 2: ĐỘC HẠI (TOXIC - CẦN CHẶN) ===



    toxic_comments = [



        # -- Chửi bới & Xúc phạm nặng --



        'Đồ ngu', 'Thằng chó', 'Con điên', 'Mày bị hâm à', 'Óc chó',



        'Biến đi', 'Cút xéo', 'Chết đi', 'Thứ rác rưởi', 'Đồ vô văn hóa',



        'Bố láo mất dạy', 'Câm mồm', 'Đập vỡ mặt mày', 'Thứ bần tiện',



        'Mày mù à', 'Súc vật', 'Ngu dốt', 'Thối nát', 'Rác rưởi',



        'Đồ ăn hại', 'Vô dụng', 'Đầu đất', 'Não tàn', 'Óc heo', 'Bại não',



        'Mày bị ngáo à', 'Thằng thần kinh', 'Con đĩ', 'Thằng mặt lồn',



        'Cả lò nhà mày', 'Dòng thứ vô học', 'Đồ nhà quê', 'Bọn bần nông',



        'Thằng khuyết tật', 'Con phò', 'Lũ mọi rợ', 'Bọn thất học',



        



        # -- Lừa đảo & Gian thương (Scam) --



        'Lừa đảo trắng trợn', 'Treo đầu dê bán thịt chó', 'Shop lừa đảo',



        'Gian thương', 'Bán hàng đểu', 'Hàng fake lòi', 'Đồ bịp bợm',



        'Lấy tiền rồi bùng', 'Làm ăn thất đức', 'Cả lò nhà mày lừa đảo',



        'Báo công an', 'Tao phốt mày', 'Đừng mua bọn này', 'Hàng như cứt',



        'Phí tiền', 'Trả lại tiền cho bố', 'Bọn ăn cướp', 'Shop làm ăn bát nháo',



        



        # -- Teencode & Chửi thề (Slang Toxic) --



        'Vcl', 'Đm', 'Đkm', 'Vãi l', 'Như cc', 'Xạo chó', 'Đéo mua',



        'Ngu vcl', 'Hãm l', 'Con ml', 'Cmm', 'Clgt', 'Đéo cần',



        'Cút mẹ mày đi', 'Thằng ôn vật', 'Vãi cứt', 'Như lồn',



        'Cái đcm', 'Đmm', 'Vl', 'Vcc', 'Như cái đầu buồi', 'Ăn cặc',



        'Bú liếm', 'Sml', 'Mặt l', 'Thằng tml', 'Con cmn', 'Dkm', 'Đjt',



        'Loz', 'Lìn', 'Kẹc', 'Đách', 'Dell', 'Đéo tin', 'Ngu vcc',



        



        # -- Đe dọa & Công kích cá nhân --



        'Tao tìm đến tận nhà', 'Mày coi chừng tao', 'Ra đường cẩn thận',



        'Tao đánh chết mẹ mày', 'Đù má mày', 'Địt mẹ mày',



        'Tao giết mày', 'Mày không sống yên đâu', 'Tao cắt gân mày',



        'Đập chết giờ', 'Xử đẹp mày', 'Cho mày lên đường',



        'Sủa tiếp đi', 'Câm cái họng lại', 'Bớt sủa', 'Nhìn cái mặt muốn đấm',



        'Thứ đàn bà', 'Chấp vặt', 'Đồ hèn', 'Mày không đáng mặt đàn ông'



    ] * 2
    
    df = pd.concat([
        pd.DataFrame({'text': clean_comments, 'label': 0}),
        pd.DataFrame({'text': toxic_comments, 'label': 1})
    ], ignore_index=True)

    def pre_process(text):
        return text.lower().translate(str.maketrans('', '', string.punctuation))

    svm_model = LinearSVC(dual=True, max_iter=10000)
    clf = CalibratedClassifierCV(svm_model) 
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), clf)
    model.fit(df['text'].apply(pre_process), df['label'])
    return model, pre_process

model, pre_process = train_model()

# --- API XỬ LÝ (LƯU VÀO HISTORY) ---
class Item(BaseModel):
    text: str

@app.post("/predict")
def predict_toxic(item: Item):
    text_lower = item.text.lower()
    processed_text = pre_process(item.text)
    prediction = model.predict([processed_text])[0]
    proba = model.predict_proba([processed_text])[0]
    confidence = round(proba[prediction] * 100, 2)
    
    if prediction == 1 and confidence < 60:
        result = "CLEAN"
    else:
        result = "TOXIC" if prediction == 1 else "CLEAN"
    
    # LƯU VÀO DATABASE HISTORY
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO history (timestamp, content, label, confidence) VALUES (?, ?, ?, ?)",
                  (now, item.text, result, confidence))
        conn.commit()
        conn.close()
    except Exception as e:
        print("Lỗi lưu history:", e)

    # Highlight từ khóa
    detected_words = []
    if result == "TOXIC":
        for word in TOXIC_KEYWORDS:
            if word in text_lower:
                detected_words.append(word)
    
    return {"result": result, "confidence": confidence, "keywords": detected_words}

# --- API PHẢN HỒI (LƯU VÀO FEEDBACK) ---
class FeedbackItem(BaseModel):
    text: str
    prediction: str

@app.post("/feedback")
def report_error(item: FeedbackItem):
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        # Lệnh này sẽ thành công vì bảng feedback đã được tạo ở hàm init_db trên cùng
        c.execute("INSERT INTO feedback (text, prediction) VALUES (?, ?)", 
                  (item.text, item.prediction))
        conn.commit()
        conn.close()
        return {"status": "success", "message": "Đã ghi nhận phản hồi!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}