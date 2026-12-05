import streamlit as st
from streamlit_option_menu import option_menu
import cv2
import numpy as np
import pandas as pd
import sqlite3
import json
import joblib
import os
from datetime import datetime
import plotly.express as px
from fpdf import FPDF
from image_processor import process_and_segment_mri

# --- 1. إعدادات الصفحة والتصميم الليلي الفخم ---
st.set_page_config(
    page_title="NeuroVision AI | جامعة المحويت",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif !important;
        direction: rtl;
    }
    
    /* ترويسة الجامعة بتدرج ليلي ملكي */
    .uni-header {
        background: linear-gradient(135deg, #090e17 0%, #0f766e 50%, #0284c7 100%);
        padding: 25px;
        border-radius: 15px;
        color: #f8fafc;
        text-align: center;
        margin-bottom: 25px;
        border: 1px solid #14b8a6;
        box-shadow: 0 10px 30px rgba(20, 184, 166, 0.2);
    }
    .uni-header h1 {
        color: #ffffff !important;
        font-weight: 800;
        margin-bottom: 5px;
        font-size: 28px;
    }
    .uni-header p {
        color: #cbd5e1;
        font-size: 16px;
        margin: 0;
    }

    /* بطاقات الإحصائيات الداكنة */
    .stMetric {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
        border-right: 5px solid #14b8a6;
        color: #f8fafc;
    }
    
    /* صندوق تسجيل الدخول */
    .login-box {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid #334155;
        box-shadow: 0 10px 25px rgba(0,0,0,0.5);
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. نظام إدارة الجلسة وتسجيل الدخول (Security & Access Control) ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_role" not in st.session_state:
    st.session_state.user_role = ""

def login_screen():
    st.markdown("""
        <div class="uni-header">
            <h1>جامعة المحويت - كلية العلوم التطبيقية والإنسانية (شبام)</h1>
            <p>بوابة الدخول الآمنة لمنظومة NeuroVision AI للتشخيص الطبي</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        st.markdown("<div class='login-box'>", unsafe_allow_html=True)
        if os.path.exists("university_logo.png"):
            st.image("university_logo.png", width=110)
        elif os.path.exists("university_logo.jpg"):
            st.image("university_logo.jpg", width=110)
            
        st.subheader("🔐 تسجيل الدخول للنظام الطبي")
        st.caption("يرجى إدخال بيانات الاعتماد الخاصة بالطبيب أو مدير النظام")
        
        username = st.text_input("اسم المستخدم (Username)", placeholder="admin")
        password = st.text_input("كلمة المرور (Password)", type="password", placeholder="••••••")
        
        if st.button("دخول آمن للنظام 🚀", type="primary", use_container_width=True):
            # بيانات الدخول المعتمدة للعرض والمناقشة
            users = {"admin": "1234", "doctor": "neuro2026", "zainab": "2026"}
            if username in users and users[username] == password:
                st.session_state.logged_in = True
                st.session_state.user_role = username
                st.rerun()
            else:
                st.error("⚠️ اسم المستخدم أو كلمة المرور غير صحيحة! (جربي: admin / 1234)")
        st.markdown("</div>", unsafe_allow_html=True)

if not st.session_state.logged_in:
    login_screen()
    st.stop()

# --- 3. عرض الترويسة الجامعية بعد تسجيل الدخول ---
st.markdown("""
    <div class="uni-header">
        <h1>جامعة المحويت - كلية العلوم التطبيقية والإنسانية (شبام)</h1>
        <p>قسم تكنولوجيا المعلومات | منظومة NeuroVision AI للتشخيص الطبي وإدارة الحالات</p>
    </div>
""", unsafe_allow_html=True)

# --- 4. تهيئة قاعدة البيانات (SQLite) ---
def init_db():
    conn = sqlite3.connect("neurovision_cases.db", check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_name TEXT,
                    age INTEGER,
                    gender TEXT,
                    diagnosis TEXT,
                    confidence REAL,
                    tumor_area INTEGER,
                    tumor_percent REAL,
                    status TEXT,
                    exam_date TEXT
                )''')
    conn.commit()
    return conn

conn = init_db()

# --- 5. تحميل النموذج المدرب ومقاييس الجودة ---
@st.cache_resource
def load_ai_assets():
    model = joblib.load("brain_tumor_model.pkl")
    with open("model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics

model, metrics = load_ai_assets()

def extract_features_from_array(img_bgr):
    img_resized = cv2.resize(img_bgr, (256, 256))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    mean_val = np.mean(blurred)
    std_val = np.std(blurred)
    max_val = np.max(blurred)
    
    _, thresh = cv2.threshold(blurred, 155, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.dilate(cv2.erode(thresh, kernel, iterations=2), kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    max_area, perimeter, aspect_ratio = 0, 0, 0
    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        max_area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        _, _, w, h = cv2.boundingRect(largest)
        aspect_ratio = float(w) / h if h > 0 else 0

    hist = cv2.calcHist([blurred], [0], None, [8], [0, 256]).flatten()
    hist = hist / np.sum(hist)
    return np.array([[mean_val, std_val, max_val, max_area, perimeter, aspect_ratio] + list(hist)])

def generate_medical_pdf(case_row):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Al-Mahwit University - NeuroVision AI Medical Report", ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Case ID: #{case_row['id']}  |  Date: {case_row['exam_date']}", ln=True)
    pdf.cell(200, 10, txt=f"Patient Name: {case_row['patient_name']}  |  Age: {case_row['age']}  |  Gender: {case_row['gender']}", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 13)
    res_en = "Tumor Detected (Positive)" if "إيجابي" in case_row['diagnosis'] else "Normal Brain MRI (Negative)"
    pdf.cell(200, 10, txt=f"AI Diagnosis Result: {res_en}", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Model Confidence: {case_row['confidence']}%", ln=True)
    pdf.cell(200, 10, txt=f"Segmented Region Area: {case_row['tumor_area']} pixels ({case_row['tumor_percent']}% of brain scan)", ln=True)
    pdf.cell(200, 10, txt=f"Clinical Workflow Status: {case_row['status']}", ln=True)
    pdf.ln(15)
    
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 8, txt="Note: This report is generated by an AI Computer Vision Decision Support System (Department of IT) and must be reviewed by a certified radiologist/neurologist.")
    return pdf.output(dest="S").encode("latin-1")

# --- 6. القائمة الجانبية الداكنة الفخمة ---
with st.sidebar:
    if os.path.exists("university_logo.png"):
        st.image("university_logo.png", width=120)
    elif os.path.exists("university_logo.jpg"):
        st.image("university_logo.jpg", width=120)
    else:
        st.image("https://cdn-icons-png.flaticon.com/512/2491/2491418.png", width=85)
        
    st.markdown("### 🎓 جامعة المحويت")
    st.caption(f"المستخدم النشط: **{st.session_state.user_role}** | قسم IT")
    st.divider()
    
    selected = option_menu(
        menu_title="لوحة التحكم الرئيسية",
        options=[
            "مختبر التشخيص والرؤية",
            "لوحة القيادة التنفيذية",
            "إدارة الحالات والمرضى",
            "مركز الجودة وتقييم النموذج",
            "بوابة إدارة المشروع"
        ],
        icons=["cpu", "speedometer2", "folder2-open", "check2-circle", "kanban"],
        menu_icon="grid-fill",
        default_index=0,
        styles={
            "container": {"padding": "5px", "background-color": "#1e293b"},
            "icon": {"color": "#14b8a6", "font-size": "18px"},
            "nav-link": {"font-size": "15px", "text-align": "right", "margin": "3px", "color": "#e2e8f0", "font-family": "Cairo", "--hover-color": "#334155"},
            "nav-link-selected": {"background": "linear-gradient(90deg, #0f766e, #0284c7)", "color": "white"},
        }
    )
    st.divider()
    st.info("👩‍💻 إعداد الطالبة: زينب فؤاد\n📚 تخصص تكنولوجيا المعلومات - سنة ثالثة")
    if st.button("🔒 تسجيل الخروج", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

# ==============================================================================
# القسم 1: مختبر التشخيص والرؤية بالحاسوب (AI Vision Lab)
# ==============================================================================
if selected == "مختبر التشخيص والرؤية":
    st.title("🧠 مختبر التشخيص الطبي بالرؤية بالحاسوب")
    st.markdown("قم بإدخال بيانات المريض ورفع صورة الرنين المغناطيسي (**MRI**) لتطبيق خوارزميات معالجة الصور والتصنيف الذكي.")
    
    col_form, col_upload = st.columns([1, 1])
    with col_form:
        st.subheader("1. بيانات المريض")
        p_name = st.text_input("اسم المريض (يفضل بالأحرف الإنجليزية للتقرير الطبي)", placeholder="مثال: Ahmed Ali")
        c1, c2 = st.columns(2)
        p_age = c1.number_input("العمر", min_value=1, max_value=120, value=35)
        p_gender = c2.selectbox("الجنس", ["Male", "Female"])
        
    with col_upload:
        st.subheader("2. رفع صورة الأشعة (MRI)")
        uploaded_file = st.file_uploader("اختر صورة أشعة رنين مغناطيسي (JPG, PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, 1)
        
        st.divider()
        if st.button("🚀 بدء التحليل ومعالجة الصورة الآن", type="primary", use_container_width=True):
            with st.spinner("جاري تطبيق الفلاتر المكانية، العزل المورفولوجي، والتصنيف الذكي..."):
                seg_results = process_and_segment_mri(img_bgr)
                
                feats = extract_features_from_array(img_bgr)
                prediction = model.predict(feats)[0]
                probabilities = model.predict_proba(feats)[0]
                confidence = round(np.max(probabilities) * 100, 2)
                
                diagnosis_text = "إيجابي - يوجد اشتباه بورم دماغي" if prediction == 1 else "سلبي - الدماغ سليم"
                
                st.subheader("📊 نتيجة التشخيص الآلي")
                if prediction == 1:
                    st.error(f"⚠️ **التشخيص:** {diagnosis_text} | **نسبة ثقة النموذج:** {confidence}%")
                else:
                    st.success(f"✅ **التشخيص:** {diagnosis_text} | **نسبة ثقة النموذج:** {confidence}%")
                
                m1, m2, m3 = st.columns(3)
                m1.metric("نسبة الثقة (Confidence)", f"{confidence}%")
                m2.metric("مساحة المنطقة المعزولة", f"{seg_results['area_pixels']} px")
                m3.metric("نسبة الورم من الدماغ", f"{seg_results['percentage']}%")
                
                st.subheader("🔬 خطوات معالجة الصور (Image Processing Pipeline)")
                p1, p2, p3, p4 = st.columns(4)
                p1.image(cv2.cvtColor(seg_results["original"], cv2.COLOR_BGR2RGB), caption="1. الصورة الأصلية (256x256)", use_container_width=True)
                p2.image(seg_results["blurred"], caption="2. الفلتر الغاوسي (إزالة التشويش)", use_container_width=True)
                p3.image(seg_results["segmented"], caption="3. العتبة والعمليات المورفولوجية", use_container_width=True)
                p4.image(cv2.cvtColor(seg_results["final_result"], cv2.COLOR_BGR2RGB), caption="4. تحديد وعزل الورم النهائي", use_container_width=True)
                
                patient_final_name = p_name.strip() if p_name.strip() != "" else "Unknown Patient"
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                c = conn.cursor()
                c.execute('''INSERT INTO cases (patient_name, age, gender, diagnosis, confidence, tumor_area, tumor_percent, status, exam_date)
                             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                          (patient_final_name, p_age, p_gender, diagnosis_text, confidence, seg_results['area_pixels'], seg_results['percentage'], "Under Review", now_str))
                conn.commit()
                st.toast("تم حفظ سجل المريض في قاعدة بيانات إدارة الحالات بنجاح!", icon="💾")

# ==============================================================================
# القسم 2: لوحة القيادة التنفيذية (Executive Dashboard)
# ==============================================================================
elif selected == "لوحة القيادة التنفيذية":
    st.title("📈 لوحة القيادة والإحصائيات التنفيذية")
    df = pd.read_sql_query("SELECT * FROM cases", conn)
    
    total_cases = len(df)
    positive_cases = len(df[df["diagnosis"].str.contains("إيجابي")]) if total_cases > 0 else 0
    negative_cases = total_cases - positive_cases
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("إجمالي الفحوصات المسجلة", total_cases)
    c2.metric("حالات الأورام المكتشفة", positive_cases)
    c3.metric("الحالات السليمة", negative_cases)
    c4.metric("الحساسية الطبية للنموذج", f"{metrics['recall']}%")
    
    st.divider()
    if total_cases > 0:
        g1, g2 = st.columns(2)
        with g1:
            fig_pie = px.pie(df, names="diagnosis", title="توزيع نتائج الفحوصات الطبية", color_discrete_sequence=["#ef4444", "#14b8a6"], template="plotly_dark")
            st.plotly_chart(fig_pie, use_container_width=True)
        with g2:
            fig_bar = px.bar(df, x="patient_name", y="tumor_percent", color="diagnosis", title="نسبة مساحة الورم لكل مريض (%)", labels={"patient_name": "المريض", "tumor_percent": "النسبة %"}, template="plotly_dark")
            st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("لا توجد فحوصات مسجلة بعد. اذهب إلى 'مختبر التشخيص والرؤية' لإجراء أول فحص وسيتم تحديث الرسوم البيانية تلقائياً.")

# ==============================================================================
# القسم 3: إدارة الحالات والمرضى (Patient Case Management)
# ==============================================================================
elif selected == "إدارة الحالات والمرضى":
    st.title("🗂️ نظام إدارة الحالات الطبية وسجلات المرضى")
    df = pd.read_sql_query("SELECT * FROM cases ORDER BY id DESC", conn)
    
    if len(df) > 0:
        st.dataframe(df, use_container_width=True)
        st.divider()
        st.subheader("⚙️ تحديث حالة المتابعة وإصدار التقرير الطبي (PDF)")
        
        col_sel, col_stat, col_pdf = st.columns([1, 1, 1])
        case_ids = df["id"].tolist()
        selected_id = col_sel.selectbox("اختر رقم ملف المريض (Case ID)", case_ids)
        
        new_status = col_stat.selectbox("تحديث حالة سير العمل (Workflow Status)", ["Under Review", "Approved - Surgery Required", "Approved - Follow Up", "Closed - Normal"])
        if col_stat.button("تحديث الحالة"):
            c = conn.cursor()
            c.execute("UPDATE cases SET status = ? WHERE id = ?", (new_status, selected_id))
            conn.commit()
            st.success("تم تحديث حالة المريض بنجاح!")
            st.rerun()
            
        case_row = df[df["id"] == selected_id].iloc[0]
        pdf_bytes = generate_medical_pdf(case_row)
        col_pdf.write("تصدير التقرير الرسمي:")
        col_pdf.download_button(
            label="📄 تحميل التقرير الطبي (PDF)",
            data=pdf_bytes,
            file_name=f"Medical_Report_Case_{selected_id}.pdf",
            mime="application/pdf"
        )
    else:
        st.warning("سجل المرضى فارغ حالياً. قم بإجراء فحص في المختبر لإضافة أول حالة.")

# ==============================================================================
# القسم 4: مركز الجودة وتقييم النموذج (Quality Assurance & Metrics)
# ==============================================================================
elif selected == "مركز الجودة وتقييم النموذج":
    st.title("🎯 مركز ضمان الجودة وتقييم أداء نموذج الذكاء الاصطناعي")
    st.markdown("في إدارة المشاريع الطبية، يُعد قياس الجودة وتقليل الأخطاء السلبية الكاذبة (**False Negatives**) أولوية قصوى.")
    
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("الدقة الكلية (Accuracy)", f"{metrics['accuracy']}%")
    q2.metric("الحساسية الطبية (Recall)", f"{metrics['recall']}%")
    q3.metric("الضبط (Precision)", f"{metrics['precision']}%")
    q4.metric("مقياس التوازن (F1-Score)", f"{metrics['f1_score']}%")
    
    st.divider()
    col_cm, col_info = st.columns([1, 1])
    with col_cm:
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="توقع النظام (Predicted)", y="الحالة الحقيقية (Actual)", color="العدد"),
            x=["سليم (No)", "ورم (Yes)"],
            y=["سليم (No)", "ورم (Yes)"],
            color_continuous_scale="Teal",
            title="مصفوفة الارتباك (Confusion Matrix)",
            template="plotly_dark"
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
    with col_info:
        st.subheader("📋 تحليل الجودة وإحصائيات البيانات")
        st.write(f"- **إجمالي صور التدريب والاختبار:** {metrics['total_images']} صورة رنين مغناطيسي.")
        st.write(f"- **عدد الصور المصابة (Yes):** {metrics['yes_count']} صورة.")
        st.write(f"- **عدد الصور السليمة (No):** {metrics['no_count']} صورة.")
        st.success("**لماذا نركز على الحساسية (Recall = 93.55%)؟**\nلأن اكتشاف 93.55% من المرضى المصابين يقلل من خطر إخبار مريض مصاب بأنه سليم (False Negative)، وهو المعيار الذهبي في أنظمة التشخيص الطبي المساعدة.")

# ==============================================================================
# القسم 5: بوابة إدارة المشروع (Project Management Hub)
# ==============================================================================
elif selected == "بوابة إدارة المشروع":
    st.title("📅 بوابة إدارة المشروع (Project Management Hub)")
    st.markdown("توثيق منهجية إدارة المشروع، هيكل تجزئة العمل (**WBS**)، والجدول الزمني للتنفيذ (**Gantt Chart**).")
    
    tab1, tab2, tab3 = st.tabs(["📜 ميثاق المشروع (Project Charter)", "📊 مخطط جانت الزمني (Gantt Chart)", "⚠️ سجل المخاطر (Risk Register)"])
    
    with tab1:
        st.subheader("ميثاق مشروع NeuroVision AI")
        st.table(pd.DataFrame({
            "البند الإداري": ["اسم المشروع", "الجهة الأكاديمية", "مديرة المشروع والمطورة", "مدة التنفيذ", "الهدف الرئيسي", "نطاق المشروع (Scope)", "أصحاب المصلحة (Stakeholders)"],
            "التفاصيل": [
                "نظام الكشف المبكر وعزل أورام الدماغ بالرؤية بالحاسوب",
                "جامعة المحويت - كلية العلوم التطبيقية والإنسانية (شبام) - قسم IT",
                "زينب فؤاد (المستوى الثالث)",
                "30 يوماً (4 أسابيع عمل بنظام Agile Sprints)",
                "بناء نظام تشخيصي مساعد بدقة تتجاوز 85% وحساسية طبية تتجاوز 90%",
                "معالجة صور MRI، عزل الورم، التصنيف الآلي، إدارة سجلات المرضى، وتوليد تقارير PDF",
                "الطالبة (المطورة)، أستاذ المادة (المشرف)، الأطباء وأخصائيو الأشعة (المستفيدون)"
            ]
        }))
        
    with tab2:
        st.subheader("الجدول الزمني ومراحل العمل (WBS & Gantt Chart)")
        gantt_df = pd.DataFrame([
            dict(Task="1. التخطيط وميثاق المشروع وتجهيز البيانات", Start='2026-12-01', Finish='2026-12-07', Phase="الأسبوع 1: التأسيس"),
            dict(Task="2. تطوير محرك معالجة الصور وعزل الورم (OpenCV)", Start='2026-12-08', Finish='2026-12-14', Phase="الأسبوع 2: الرؤية بالحاسوب"),
            dict(Task="3. استخراج الميزات وتدريب نموذج الذكاء الاصطناعي", Start='2026-12-15', Finish='2026-12-21', Phase="الأسبوع 3: الذكاء الاصطناعي"),
            dict(Task="4. بناء الواجهة الضخمة وقاعدة البيانات والرفع السحابي", Start='2026-12-22', Finish='2026-12-30', Phase="الأسبوع 4: هندسة البرمجيات")
        ])
        fig_gantt = px.timeline(gantt_df, x_start="Start", x_end="Finish", y="Task", color="Phase", title="الخطة الزمنية لتنفيذ المشروع (30 يوماً)", template="plotly_dark")
        fig_gantt.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_gantt, use_container_width=True)
        
    with tab3:
        st.subheader("خطة إدارة المخاطر (Risk Management Plan)")
        st.table(pd.DataFrame({
            "الخطر المحتمل": ["وجود تشويش في صور الأشعة", "خطأ سلبي كاذب (عدم اكتشاف ورم موجود)", "فقدان بيانات المرضى بعد إغلاق البرنامج"],
            "درجة الخطورة": ["متوسطة", "عالية جداً", "عالية"],
            "استراتيجية التخفيف والحل": [
                "تطبيق الفلتر الغاوسي والعمليات المورفولوجية لتنظيف الصورة قبل التحليل",
                "تحسين عتبة العزل ورفع مقياس الحساسية الطبية (Recall) إلى 93.55%",
                "ربط النظام بقاعدة بيانات SQLite دائمة مع إمكانية تصدير تقارير PDF فورية"
            ]
        }))