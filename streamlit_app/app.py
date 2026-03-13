# =============================================
# Streamlit Frontend - Insurance Fraud Prediction
# =============================================
# Streamlit بيخلينا نعمل واجهة مستخدم (UI) بسهولة بـ Python بس

import streamlit as st
import requests
import json

# ====== إعدادات الصفحة ======
st.set_page_config(
    page_title="Insurance Fraud Detection",
    page_icon="🚗",
    layout="wide"
)

# ====== العنوان ======
st.title("🚗 Insurance Fraud Detection System")
st.markdown("Enter claim details below to predict whether the claim is **fraudulent** or **legitimate**.")
st.markdown("---")

# ====== عنوان الـ API ======
API_URL = "http://127.0.0.1:8000/predict"

# ====== الفورم ======
# بنستخدم columns عشان ننظم الشكل
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📋 Policy Details")
    policy_state = st.selectbox("Policy State", ["CA", "FL", "GA", "IL", "MI", "NC", "NY", "OH", "PA", "TX"])
    policy_deductible = st.selectbox("Policy Deductible ($)", [200, 300, 400, 500, 600, 700, 800, 1000])
    policy_annual_premium = st.number_input("Annual Premium ($)", min_value=500.0, max_value=2000.0, value=1050.0, step=50.0)

with col2:
    st.subheader("👤 Insured Person")
    insured_age = st.slider("Age", min_value=18, max_value=75, value=35)
    insured_sex = st.selectbox("Sex", ["MALE", "FEMALE", "OTHER"])
    insured_education_level = st.selectbox("Education", ["High School", "College", "Masters", "PhD"])
    insured_occupation = st.selectbox("Occupation", ["Clerk", "Doctor", "Engineer", "Lawyer", "Manager", "Sales", "Teacher", "Technician"])
    insured_hobbies = st.selectbox("Hobbies", ["camping", "chess", "hiking", "movies", "paintball", "reading", "yachting"])

with col3:
    st.subheader("💰 Claim Details")
    claim_amount = st.number_input("Claim Amount ($)", min_value=500.0, max_value=30000.0, value=12000.0, step=500.0)
    total_claim_amount = st.number_input("Total Claim Amount ($)", min_value=500.0, max_value=30000.0, value=15000.0, step=500.0)
    witnesses = st.slider("Number of Witnesses", min_value=0, max_value=5, value=2)
    police_report_available = st.selectbox("Police Report Available", ["Yes", "No"])

st.markdown("---")

col4, col5 = st.columns(2)

with col4:
    st.subheader("🚨 Incident Details")
    incident_type = st.selectbox("Incident Type", ["Multi-vehicle Collision", "Parked Car", "Single Vehicle Collision", "Vehicle Theft"])
    collision_type = st.selectbox("Collision Type", ["Front", "Rear", "Side", "Unknown"])
    incident_severity = st.selectbox("Incident Severity", ["Minor Damage", "Major Damage", "Total Loss"])
    authorities_contacted = st.selectbox("Authorities Contacted", ["Police", "Fire", "Ambulance", "Nobody"])

with col5:
    st.subheader("📍 Incident Location & Time")
    incident_state = st.selectbox("Incident State", ["CA", "FL", "GA", "IL", "MI", "NC", "NY", "OH", "PA", "TX"])
    incident_hour_of_the_day = st.slider("Hour of Incident", min_value=0, max_value=23, value=14)
    incident_month = st.slider("Month of Incident", min_value=1, max_value=12, value=6)
    incident_day_of_week = st.selectbox("Day of Week", [("Monday", 0), ("Tuesday", 1), ("Wednesday", 2), ("Thursday", 3), ("Friday", 4), ("Saturday", 5), ("Sunday", 6)], format_func=lambda x: x[0])
    number_of_vehicles_involved = st.slider("Vehicles Involved", min_value=1, max_value=4, value=2)
    bodily_injuries = st.slider("Bodily Injuries", min_value=0, max_value=4, value=1)

st.markdown("---")

# ====== زرار التنبؤ ======
if st.button("🔍 Predict Fraud", type="primary", use_container_width=True):
    # تجهيز البيانات
    payload = {
        "policy_state": policy_state,
        "policy_deductible": policy_deductible,
        "policy_annual_premium": policy_annual_premium,
        "insured_age": insured_age,
        "insured_sex": insured_sex,
        "insured_education_level": insured_education_level,
        "insured_occupation": insured_occupation,
        "insured_hobbies": insured_hobbies,
        "incident_type": incident_type,
        "collision_type": collision_type,
        "incident_severity": incident_severity,
        "authorities_contacted": authorities_contacted,
        "incident_state": incident_state,
        "incident_hour_of_the_day": incident_hour_of_the_day,
        "number_of_vehicles_involved": number_of_vehicles_involved,
        "bodily_injuries": bodily_injuries,
        "witnesses": witnesses,
        "police_report_available": police_report_available,
        "claim_amount": claim_amount,
        "total_claim_amount": total_claim_amount,
        "incident_month": incident_month,
        "incident_day_of_week": incident_day_of_week[1]  # القيمة الرقمية
    }

    try:
        # إرسال الطلب للـ API
        response = requests.post(API_URL, json=payload, timeout=10)

        if response.status_code == 200:
            result = response.json()

            # عرض النتيجة
            st.markdown("---")
            st.subheader("📊 Prediction Result")

            res_col1, res_col2, res_col3 = st.columns(3)

            with res_col1:
                if result["prediction"] == "FRAUD":
                    st.error(f"🚨 **{result['prediction']}**")
                else:
                    st.success(f"✅ **{result['prediction']}**")

            with res_col2:
                st.metric("Fraud Probability", f"{result['fraud_probability']:.2%}")

            with res_col3:
                st.metric("Confidence", f"{result['confidence']}%")

            # تفاصيل إضافية
            with st.expander("View Details"):
                st.json(result)
                st.write(f"**Threshold used:** {result['threshold_used']}")
                st.write(f"If fraud probability >= {result['threshold_used']}, the claim is flagged as FRAUD.")

        else:
            st.error(f"API Error: {response.text}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API! Make sure FastAPI is running on http://127.0.0.1:8000")
        st.info("Run this command first: `uvicorn main:app --reload`")
    except Exception as e:
        st.error(f"Error: {str(e)}")

# ====== الفوتر ======
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Vehicle Insurance Fraud Detection System | Machine Learning Project"
    "</div>",
    unsafe_allow_html=True
)
