from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "failure_model.joblib"


st.set_page_config(
    page_title="스마트팩토리 고장 예측",
    page_icon="🏭",
    layout="centered",
)


@st.experimental_singleton
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        st.stop()

    return joblib.load(MODEL_PATH)


model = load_model()
feature_columns = [
    "temperature",
    "pressure",
    "vibration",
    "humidity",
    "production_speed",
    "cycle_time",
]

# 변수 중요도 표 생성
importance_df = pd.DataFrame(
    {
        "센서 변수": feature_columns,
        "중요도": model.feature_importances_,
    }
).sort_values(by="중요도", ascending=False)

st.subheader("고장 예측 변수 중요도")
st.bar_chart(importance_df.set_index("센서 변수"))


st.title("🏭 스마트팩토리 설비 고장 예측")
st.write("설비 센서값을 입력하면 AI 모델이 고장 위험을 예측합니다.")


temperature = st.number_input(
    "온도",
    min_value=0.0,
    max_value=150.0,
    value=70.0,
    step=1.0,
)

pressure = st.number_input(
    "압력",
    min_value=0.0,
    max_value=100.0,
    value=30.0,
    step=1.0,
)

vibration = st.number_input(
    "진동",
    min_value=0.0,
    max_value=20.0,
    value=4.0,
    step=0.1,
)

humidity = st.number_input(
    "습도",
    min_value=0.0,
    max_value=100.0,
    value=45.0,
    step=1.0,
)

production_speed = st.number_input(
    "생산 속도",
    min_value=0.0,
    max_value=300.0,
    value=100.0,
    step=1.0,
)

cycle_time = st.number_input(
    "작업 시간",
    min_value=0.0,
    max_value=200.0,
    value=60.0,
    step=1.0,
)

threshold = st.slider(
    "고장 판정 기준",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05,
)


if st.button("고장 예측하기"):
    input_data = pd.DataFrame(
        [
            {
                "temperature": temperature,
                "pressure": pressure,
                "vibration": vibration,
                "humidity": humidity,
                "production_speed": production_speed,
                "cycle_time": cycle_time,
            }
        ]
    )

    failure_probability = model.predict_proba(input_data)[0, 1]
    predicted_failure = failure_probability >= threshold
    risk_percent = failure_probability * 100

st.metric(
    label="고장 위험도",
    value=f"{risk_percent:.1f}%",
)

if risk_percent < 30:
    st.success("저위험: 현재 센서 상태가 비교적 안정적입니다.")

elif risk_percent < 60:
    st.warning("주의: 센서 상태를 지속적으로 확인해야 합니다.")

else:
    st.error("고위험: 설비 점검이 필요합니다.")

    st.subheader("예측 결과")

    st.metric(
        label="고장 확률",
        value=f"{failure_probability:.2%}",
    )

    st.progress(float(failure_probability))

    if predicted_failure:
        st.error("고장 위험이 감지되었습니다.")
    else:
        st.success("현재 상태는 정상으로 예측되었습니다.")

    st.write(f"적용된 판정 기준: {threshold:.0%}")