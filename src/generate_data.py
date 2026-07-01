from pathlib import Path

import numpy as np
import pandas as pd


# 난수 결과를 동일하게 재현하기 위한 설정
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# 생성할 데이터 개수
NUM_ROWS = 5000

# 프로젝트 최상위 폴더 경로
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 데이터 저장 폴더와 파일 경로
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "production_data.csv"

# data 폴더가 없으면 자동으로 생성
DATA_DIR.mkdir(parents=True, exist_ok=True)


# 기본 생산 데이터 생성
timestamps = pd.date_range(
    start="2026-01-01 00:00:00",
    periods=NUM_ROWS,
    freq="h",
)

machine_ids = rng.choice(
    ["M01", "M02", "M03", "M04", "M05"],
    size=NUM_ROWS,
)

product_types = rng.choice(
    ["A", "B", "C"],
    size=NUM_ROWS,
    p=[0.5, 0.3, 0.2],
)

temperature = rng.normal(
    loc=70,
    scale=8,
    size=NUM_ROWS,
)

pressure = rng.normal(
    loc=30,
    scale=4,
    size=NUM_ROWS,
)

vibration = rng.normal(
    loc=4,
    scale=1,
    size=NUM_ROWS,
)

humidity = rng.normal(
    loc=45,
    scale=10,
    size=NUM_ROWS,
)

production_speed = rng.normal(
    loc=100,
    scale=15,
    size=NUM_ROWS,
)

cycle_time = rng.normal(
    loc=60,
    scale=8,
    size=NUM_ROWS,
)


# 설비 이상 확률 계산
risk_score = (
    0.08 * (temperature - 75)
    + 0.25 * (vibration - 4.5)
    + 0.06 * (pressure - 32)
    + 0.03 * (humidity - 55)
    + 0.04 * (production_speed - 110)
)

failure_probability = 1 / (1 + np.exp(-risk_score))

# 이상 여부 생성: 정상 0, 이상 1
failure = rng.binomial(
    n=1,
    p=failure_probability,
)


# 데이터프레임 생성
production_data = pd.DataFrame(
    {
        "timestamp": timestamps,
        "machine_id": machine_ids,
        "product_type": product_types,
        "temperature": temperature.round(2),
        "pressure": pressure.round(2),
        "vibration": vibration.round(2),
        "humidity": humidity.round(2),
        "production_speed": production_speed.round(2),
        "cycle_time": cycle_time.round(2),
        "failure": failure,
    }
)


# 비현실적인 음수 값 방지
production_data["temperature"] = production_data[
    "temperature"
].clip(lower=0)

production_data["pressure"] = production_data[
    "pressure"
].clip(lower=0)

production_data["vibration"] = production_data[
    "vibration"
].clip(lower=0)

production_data["humidity"] = production_data[
    "humidity"
].clip(lower=0, upper=100)

production_data["production_speed"] = production_data[
    "production_speed"
].clip(lower=0)

production_data["cycle_time"] = production_data[
    "cycle_time"
].clip(lower=0)


# CSV 파일로 저장
production_data.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig",
)


# 생성 결과 출력
print("가상 공장 데이터 생성 완료")
print(f"저장 위치: {OUTPUT_PATH}")
print(f"전체 데이터 개수: {len(production_data):,}개")
print()
print("데이터 미리보기")
print(production_data.head())
print()
print("설비 이상 여부 개수")
print(production_data["failure"].value_counts())