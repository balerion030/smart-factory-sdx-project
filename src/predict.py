from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "failure_model.joblib"


# 학습된 모델 불러오기
model = joblib.load(MODEL_PATH)


# 새로운 설비 센서 데이터
new_data = pd.DataFrame(
    [
        {
            "temperature": 70,
            "pressure": 30,
            "vibration": 4,
            "humidity": 45,
            "production_speed": 100,
            "cycle_time": 60,
        },
        {
            "temperature": 90,
            "pressure": 40,
            "vibration": 7,
            "humidity": 70,
            "production_speed": 130,
            "cycle_time": 80,
        },
    ]
)


# 정상 또는 고장 예측
predictions = model.predict(new_data)

# 고장 확률 예측
failure_probabilities = model.predict_proba(new_data)[:, 1]


for index in range(len(new_data)):
    prediction = predictions[index]
    probability = failure_probabilities[index]

    if prediction == 1:
        status = "고장 위험"
    else:
        status = "정상"

    print(f"설비 데이터 {index + 1}")
    print(f"예측 결과: {status}")
    print(f"고장 확률: {probability:.2%}")
    print()