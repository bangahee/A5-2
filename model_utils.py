"""
model_utils.py
==============
연체 예측 분류 모델(Mission 23의 Random Forest)을 학습하는 공통 코드입니다.
analysis_shap.py와 app.py(보너스 대시보드)가 같은 모델을 쓰도록 한 곳에 모았습니다.

모델 입력에서 credit_score를 제외하는 이유:
    data_gen.py에서 is_overdue는 credit_score가 하위 15%인지로 직접 만들어집니다.
    credit_score를 넣으면 모델이 "신용점수가 낮으면 연체"라는 정답 규칙을 그대로 외우고,
    SHAP도 신용점수 하나만 가리키게 되어 고객의 실제 특성(부채, 연체 이력 등)으로
    판정 사유를 설명할 수 없습니다. 그래서 군집화와 같은 입력 변수 6개만 사용합니다.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = "finance_data.csv"
FEATURES = ["age", "annual_income", "spending_score", "debt_ratio",
            "credit_card_count", "overdue_count_6m"]
TARGET = "is_overdue"
FEATURE_KR = {"age": "나이", "annual_income": "연 소득(만원)", "spending_score": "소비 점수",
              "debt_ratio": "부채 비율", "credit_card_count": "신용카드 수",
              "overdue_count_6m": "6개월 연체 횟수"}
REJECT_THRESHOLD = 0.5  # 연체 예측 확률이 0.5 이상이면 거절(고위험) 판정


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.index.name = "customer_id"
    return df


def train_model(df, seed=42):
    """층화 8:2 분할 후 Random Forest를 학습합니다.

    연체(1)가 약 12%뿐인 불균형 데이터이므로 class_weight="balanced"로 소수 클래스에 가중치를 줍니다.
    (SMOTE 등은 외부 라이브러리가 필요하므로 scikit-learn 내장 기능만 사용)
    """
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=20,
        class_weight="balanced", n_jobs=-1, random_state=seed)
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test
