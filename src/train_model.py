from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "production_data.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "failure_model.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# 데이터 불러오기
data = pd.read_csv(DATA_PATH)

print("데이터 불러오기 완료")
print(f"전체 데이터 개수: {len(data):,}")
print()


# 모델 입력값으로 사용할 센서 데이터
feature_columns = [
    "temperature",
    "pressure",
    "vibration",
    "humidity",
    "production_speed",
    "cycle_time",
]

target_column = "failure"

X = data[feature_columns]
y = data[target_column]


# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=y,
)

print(f"학습 데이터 개수: {len(X_train):,}")
print(f"테스트 데이터 개수: {len(X_test):,}")
print()


# 랜덤 포레스트 모델 생성
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)


# 모델 학습
model.fit(X_train, y_train)

print("모델 학습 완료")
print()
# 센서 변수별 중요도 확인
feature_importance = pd.DataFrame(
    {
        "feature": feature_columns,
        "importance": model.feature_importances_,
    }
).sort_values(by="importance", ascending=False)

print("변수 중요도")
print(feature_importance)
print()


# 테스트 데이터 예측
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]


# 모델 성능 계산
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)

print("모델 성능")
print(f"정확도: {accuracy:.4f}")
print(f"정밀도: {precision:.4f}")
print(f"재현율: {recall:.4f}")
print(f"F1 점수: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print()

print("혼동 행렬")
print(confusion_matrix(y_test, predictions))
print()

print("상세 평가 결과")
print(classification_report(y_test, predictions, digits=4))


# 학습된 모델 저장
joblib.dump(model, MODEL_PATH)

print(f"모델 저장 완료: {MODEL_PATH}")