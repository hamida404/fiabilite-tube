import streamlit as st
import pandas as pd
import numpy as np
import datetime
import re
from PIL import Image, ImageEnhance

st.set_page_config(
    page_title="Smart Lab Tube Reliability AI",
    page_icon="🔬",
    layout="wide"
)

if "history" not in st.session_state:
    st.session_state.history = []

if "defective_lots" not in st.session_state:
    st.session_state.defective_lots = ["LOT2026-X9", "LOT2025-88"]

TUBES_DB = {
    "EDTA (Mauve / البنفسجي)": {
        "analyses": ["FNS", "HbA1c", "Groupage sanguin", "VS", "Réticulocytes"],
        "max_hours": 24,
        "strict_fill": False,
        "additive": "K2-EDTA / K3-EDTA"
    },
    "Citrate (Bleu / الأزرق)": {
        "analyses": ["TP", "TCK", "Fibrinogène", "D-Dimères", "Facteurs de coagulation"],
        "max_hours": 4,
        "strict_fill": True,
        "additive": "Citrate de sodium 3.2%"
    },
    "Sec / Gel (Rouge-Jaune / الأحمر-الأصفر)": {
        "analyses": ["Glycémie", "Urée", "Créatinine", "CRP", "Bilan lipidique", "Bilan hépatique", "Sérologie"],
        "max_hours": 8,
        "strict_fill": False,
        "additive": "Activateur de coagulation ± Gel séparateur"
    },
    "Héparine (Vert / الأخضر)": {
        "analyses": ["Ionogramme", "Biochimie d'urgence", "Troponine", "Gaz du sang veineux"],
        "max_hours": 6,
        "strict_fill": False,
        "additive": "Héparinate de lithium"
    },
    "Fluorure (Gris / الرمادي)": {
        "analyses": ["Glycémie (conservation prolongée)", "Lactates"],
        "max_hours": 24,
        "strict_fill": False,
        "additive": "Fluorure de sodium + Oxalate de potassium"
    }
}

def rgb_to_hsv_np(rgb_arr):
    """تحويل مصفوفة RGB (0-255) إلى HSV بدقة باستخدام NumPy"""
    arr = rgb_arr.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.max(arr, axis=-1)
    minc = np.min(arr, axis=-1)
    v = maxc
    diff = maxc - minc
    s = np.where(maxc == 0, 0, diff / np.maximum(maxc, 1e-6))

    rc = (maxc - r) / np.maximum(diff, 1e-6)
    gc = (maxc - g) / np.maximum(diff, 1e-6)
    bc = (maxc - b) / np.maximum(diff, 1e-6)

    h = np.zeros_like(maxc)
    h = np.where((maxc == r), bc - gc, h)
    h = np.where((maxc == g), 2.0 + rc - bc, h)
    h = np.where((maxc == b), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = np.where(diff == 0, 0.0, h)
    return h * 360.0, s * 100.0, v * 100.0

def extract_ocr_and_qr(pil_img):
    """محاولة قراءة QR والنصوص (OCR) من ملصق الأنبوب إن توفرت المكتبات"""
    qr_text = ""
    ocr_text = ""
    found_lot = ""
    found_exp = None

    # 1. قراءة QR عبر OpenCV إن وجد
    try:
        import cv2
        arr = np.array(pil_img.convert("RGB"))
        detector = cv2.QRCodeDetector()
        val, _, _ = detector.detectAndDecode(arr)
        if val:
            qr_text = val.strip()
    except Exception:
        pass

    # 2. قراءة النصوص (OCR) عبر pytesseract إن وجد
    try:
        import pytesseract
        gray = pil_img.convert("L")
        gray = ImageEnhance.Contrast(gray).enhance(2.0)
        ocr_text = pytesseract.image_to_string(gray)
    except Exception:
        pass

    combined = f"{qr_text}{ocr_text}"

    # استخراج رقم الدفعة LOT تلقائياً
    lot_match = re.search(r"(?:LOT|L)[:\-\s]*([A-Z0-9\-]{4,15})", combined, re.IGNORECASE)
    if lot_match:
        found_lot = lot_match.group(1).upper()

    # استخراج تاريخ الصلاحية YYYY-MM-DD أو YYYY/MM أو MM/YYYY
    date_iso = re.search(r"(202[5-9]|203[0-9])[\-/](0[1-9]|1[0-2])[\-/](0[1-9]|[12][0-9]|3[01])", combined)
    if date_iso:
        try:
            found_exp = datetime.date(int(date_iso.group(1)), int(date_iso.group(2)), int(date_iso.group(3)))
        except ValueError:
            pass
    else:
        date_ym = re.search(r"(202[5-9]|203[0-9])[\-/](0[1-9]|1[0-2])", combined)
        if date_ym:
            found_exp = datetime.date(int(date_ym.group(1)), int(date_ym.group(2)), 28)

    return {
        "qr_text": qr_text,
        "ocr_text": ocr_text.strip(),
        "found_lot": found_lot,
        "found_exp": found_exp
    }

def advanced_visual_analysis(pil_img):
    """
    تحليل بصري متطور للأنبوب:
    1. كشف لون السدادة بنظام HSV لتفادي تغيرات الإضاءة
    2. قياس نسبة الامتلاء بدقة عبر التباين العمودي لصفوف العينة
    3. تحليل لون البلازما/المصل في الجزء العلوي من السائل لكشف الانحلال (Hémolyse) أو اليرقان (Ictère)
    """
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape

    # أ) تحليل السدادة (أعلى 22%، وسط العرض)
    cap_crop = rgb[int(h * 0.04):int(h * 0.22), int(w * 0.30):int(w * 0.70)]
    hue, sat, val = rgb_to_hsv_np(cap_crop)

    # تصفية البكسلات الملونة (تجاهل الخلفية البيضاء أو الظلال الداكنة جداً)
    colored_mask = (sat > 25) & (val > 20)
    if np.any(colored_mask):
        h_med = float(np.median(hue[colored_mask]))
        s_med = float(np.median(sat[colored_mask]))
    else:
        h_med, s_med = 0.0, 0.0

    if s_med < 20:
        tube_guess = "Fluorure (Gris / الرمادي)"
        cap_label = "رمادي / أبيض (Fluorure)"
    elif 195 <= h_med <= 250:
        tube_guess = "Citrate (Bleu / الأزرق)"
        cap_label = "أزرق (Citrate)"
    elif 251 <= h_med <= 325:
        tube_guess = "EDTA (Mauve / البنفسجي)"
        cap_label = "بنفسجي (EDTA)"
    elif 85 <= h_med <= 165:
        tube_guess = "Héparine (Vert / الأخضر)"
        cap_label = "أخضر (Héparine)"
    elif (h_med <= 55) or (h_med >= 326):
        tube_guess = "Sec / Gel (Rouge-Jaune / الأحمر-الأصفر)"
        cap_label = "أحمر / أصفر (Sec / Gel)"
    else:
        tube_guess = "EDTA (Mauve / البنفسجي)"
        cap_label = "غير محدد بدقة"

    # ب) قياس مستوى امتلاء الأنبوب (من 24% إلى 92% ارتفاعاً)
    body_crop = rgb[int(h * 0.24):int(h * 0.92), int(w * 0.35):int(w * 0.65)]
    b_hue, b_sat, b_val = rgb_to_hsv_np(body_crop)

    # السائل (دم أو مصل) يكون عادة أكثر تشبعاً لونياً أو أغمق من الزجاج الفارغ
    liquid_pixels = (b_sat > 22) | (b_val < 72)
    row_fill_fraction = liquid_pixels.mean(axis=1)
    filled_rows = np.sum(row_fill_fraction > 0.40)
    fill_pct = int(np.clip(round((filled_rows / max(len(row_fill_fraction), 1)) * 100 / 5) * 5, 10, 100))

    # ج) تحليل الجزء العلوي من السائل (منطقة البلازما/المصل بعد الطرد المركزي)
    filled_indices = np.where(row_fill_fraction > 0.40)[0]
    hemolysis_alert = False
    icterus_alert = False
    serum_note = "طبيعي / عينة كاملة غير مفصولة"

    if len(filled_indices) > 10:
        top_liquid = filled_indices[0]
        plasma_zone_end = min(top_liquid + max(int(len(filled_indices) * 0.30), 5), body_crop.shape[0])
        plasma_crop = body_crop[top_liquid:plasma_zone_end, :, :]
        p_hue, p_sat, p_val = rgb_to_hsv_np(plasma_crop)

        red_ratio = np.mean(((p_hue <= 15) | (p_hue >= 340)) & (p_sat > 35))
        yellow_ratio = np.mean((p_hue > 20) & (p_hue <= 60) & (p_sat > 45))

        if red_ratio > 0.45 and np.mean(p_val) > 35:
            hemolysis_alert = True
            serum_note = "احمرار ملحوظ في الطبقة العلوية (اشتباه Hémolyse)"
        elif yellow_ratio > 0.45:
            icterus_alert = True
            serum_note = "اصفرار داكن ملحوظ (اشتباه Ictère / ارتفاع البيليروبين)"

    return {
        "tube_guess": tube_guess,
        "cap_label": cap_label,
        "hue_median": round(h_med, 1),
        "fill_pct": fill_pct,
        "hemolysis_alert": hemolysis_alert,
        "icterus_alert": icterus_alert,
        "serum_note": serum_note
    }

# --- واجهة المستخدم ---
st.title("🔬 نظام الرؤية الذكية لمراقبة موثوقية الأنابيب")
st.subheader("Smart Visual & Pre-Analytical Tube Reliability Control (HSV + OCR/QR)")
st.markdown("---")

with st.sidebar:
    st.header("⚙️ إعدادات المخبر والدفعات")
    st.write("**الدفعات المعيبة (Liste noire):**")
    for lot in st.session_state.defective_lots:
        st.code(lot)
    new_lot = st.text_input("إضافة رقم دفعة معيبة:")
    if st.button("إضافة للقائمة"):
        if new_lot.strip():
            clean = new_lot.strip().upper()
            if clean not in st.session_state.defective_lots:
                st.session_state.defective_lots.append(clean)
                st.rerun()

    st.markdown("---")
    st.info("💡 **نصيحة للتصوير:** ضع الأنبوب عمودياً أمام خلفية بيضاء أو فاتحة مع إضاءة جيدة ووضوح الملصق.")

col_img, col_eval = st.columns([1.15, 1.15])

with col_img:
    st.markdown("### 1. التقاط أو رفع صورة الأنبوب")
    cam_img = st.camera_input("📸 التقط صورة مباشرة للأنبوب")
    up_img = st.file_uploader("📂 أو ارفع صورة من الجهاز (JPG / PNG)", type=["jpg", "jpeg", "png"])

    source = cam_img if cam_img is not None else up_img
    vis = None
    ocr_qr = {"qr_text": "", "ocr_text": "", "found_lot": "", "found_exp": None}

    if source is not None:
        pil_image = Image.open(source)
        st.image(pil_image, caption="الصورة قيد التحليل", use_container_width=True)

        with st.spinner("جاري تحليل اللون ومستوى الامتلاء وقراءة الملصق..."):
            vis = advanced_visual_analysis(pil_image)
            ocr_qr = extract_ocr_and_qr(pil_image)

        st.markdown("#### 🧠 نتائج التحليل البصري التلقائي:")
        c_m1, c_m2 = st.columns(2)
        c_m1.metric("السدادة المكتشفة", vis["cap_label"])
        c_m2.metric("نسبة الامتلاء المقدّرة", f"{vis['fill_pct']}%")
        st.write(f"- **حالة المصل/العينة بصرياً:** {vis['serum_note']}")
        if ocr_qr["qr_text"]:
            st.success(f"- **QR مقروء:** `{ocr_qr['qr_text']}`")
        if ocr_qr["found_lot"]:
            st.info(f"- **رقم دفعة مستخرج من الملصق:** `{ocr_qr['found_lot']}`")
        if ocr_qr["found_exp"]:
            st.info(f"- **تاريخ صلاحية مستخرج:** `{ocr_qr['found_exp']}`")

with col_eval:
    st.markdown("### 2. التحقق المخبري وإصدار القرار")
    sample_id = st.text_input("رمز العينة (Code Échantillon):", value="ECH-301")

    tube_keys = list(TUBES_DB.keys())
    default_tube_idx = tube_keys.index(vis["tube_guess"]) if (vis and vis["tube_guess"] in tube_keys) else 0
    tube_type = st.selectbox("نوع الأنبوب:", tube_keys, index=default_tube_idx)
    st.caption(f"المادة المضافة: {TUBES_DB[tube_type]['additive']}")

    all_analyses = sorted(list({a for info in TUBES_DB.values() for a in info["analyses"]}))
    analysis = st.selectbox("التحليل المطلوب:", all_analyses)

    c1, c2 = st.columns(2)
    with c1:
        default_lot = ocr_qr["found_lot"] if ocr_qr["found_lot"] else "LOT2026-A1"
        lot_num = st.text_input("رقم الدفعة (Lot):", value=default_lot)
    with c2:
        default_exp = ocr_qr["found_exp"] if ocr_qr["found_exp"] else (datetime.date.today() + datetime.timedelta(days=180))
        exp_date = st.date_input("تاريخ الصلاحية:", value=default_exp)

    default_fill = vis["fill_pct"] if vis else 100
    fill_pct = st.slider("نسبة الامتلاء المؤكدة (%):", 10, 100, int(default_fill), 5)
    hours_elapsed = st.number_input("المدة منذ السحب (ساعات):", 0.0, 72.0, 1.0, 0.5)

    c_chk1, c_chk2, c_chk3 = st.columns(3)
    with c_chk1:
        hemolysis = st.checkbox("انحلال (Hémolyse)", value=vis["hemolysis_alert"] if vis else False)
    with c_chk2:
        icterus = st.checkbox("يرقان (Ictère)", value=vis["icterus_alert"] if vis else False)
    with c_chk3:
        clotting = st.checkbox("تخثر (Coagulation)", value=False)

    vacuum_ok = st.checkbox("سلامة التفريغ (Vide normal)", value=True)

    if st.button("🔍 اعتماد الفحص وإصدار القرار", type="primary", use_container_width=True):
        errors, warnings = [], []
        today = datetime.date.today()

        if exp_date < today:
            errors.append("الأنبوب منتهي الصلاحية (Périmé).")
        elif (exp_date - today).days <= 30:
            warnings.append("صلاحية الأنبوب تنتهي خلال أقل من 30 يوماً.")

        if lot_num.strip().upper() in st.session_state.defective_lots:
            errors.append(f"الدفعة ({lot_num}) مسجلة كدفعة معيبة.")

        if not vacuum_ok:
            errors.append("خلل في تفريغ الأنبوب (Défaut de vide).")

        if analysis not in TUBES_DB[tube_type]["analyses"]:
            errors.append(f"عدم تطابق: تحليل ({analysis}) غير متوافق مع {tube_type}.")

        if TUBES_DB[tube_type]["strict_fill"] and fill_pct < 90:
            errors.append(f"نقص الحجم ({fill_pct}%): أنبوب Citrate يشترط 90% على الأقل.")
        elif fill_pct < 50:
            warnings.append(f"مستوى الامتلاء منخفض ({fill_pct}%).")

        max_h = TUBES_DB[tube_type]["max_hours"]
        if hours_elapsed > max_h:
            errors.append(f"تجاوز المدة القصوى ({hours_elapsed} س > {max_h} س).")

        if clotting and ("EDTA" in tube_type or "Citrate" in tube_type or "Héparine" in tube_type):
            errors.append("وجود خثرة دموية في أنبوب يحتوي على مانع تخثر.")

        if hemolysis:
            warnings.append("وجود انحلال دموي (Hémolyse): قد يرفع البوتاسيوم، LDH، و AST.")
        if icterus:
            warnings.append("وجود يرقان (Ictère): قد يتداخل مع بعض القياسات الطيفية.")

        if errors:
            status = "مرفوض (NON CONFORME)"
            st.error(f"### ❌ القرار النهائي: {status}")
        elif warnings:
            status = "مقبول مع تحذير (AVERTISSEMENT)"
            st.warning(f"### ⚠️ القرار النهائي: {status}")
        else:
            status = "مطابق وموثوق (CONFORME)"
            st.success(f"### ✅ القرار النهائي: {status}")

        for e in errors:
            st.write(f"- **خطأ:** {e}")
        for w in warnings:
            st.write(f"- **تحذير:** {w}")
        if not errors and not warnings:
            st.write("- جميع المعايير البصرية وما قبل التحليلية سليمة.")

        st.session_state.history.append({
            "الوقت": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "العينة": sample_id,
            "الأنبوب": tube_type,
            "التحليل": analysis,
            "الدفعة": lot_num,
            "الامتلاء %": fill_pct,
            "القرار": status,
            "الملاحظات": " | ".join(errors + warnings) if (errors + warnings) else "مطابق"
        })

st.markdown("---")
st.markdown("### 3. لوحة التتبع والإحصائيات (Traçabilité)")
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("إجمالي العينات", len(df))
    m2.metric("مطابق", len(df[df["القرار"].str.contains("CONFORME") & ~df["القرار"].str.contains("NON")]))
    m3.metric("تحذير", len(df[df["القرار"].str.contains("AVERTISSEMENT")]))
    m4.metric("مرفوض", len(df[df["القرار"].str.contains("NON CONFORME")]))

    st.dataframe(df, use_container_width=True)
    st.download_button(
        "📥 تصدير التقرير (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        "smart_tube_reliability_report.csv",
        "text/csv"
    )
