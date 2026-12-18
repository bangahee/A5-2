"""
model_utils.py
==============
연체 예측 분류 모델을 학습하는 공통 코드입니다. Mission 23의 학습된 모델 파일은 이 저장소에 없으므로,
같은 데이터로 Random Forest를 다시 학습합니다 (아래 이유로 credit_score는 입력에서 제외).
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


# ---- 고객 안내 문구: 개별 SHAP 기여도로 사유를 만듭니다 ----
# 판정 사유는 고정 문구가 아니라 그 고객의 SHAP 값에서 나와야 합니다.
# 예) 연체 0회·연 소득 1,500만원 고객의 거절 사유는 '연체 이력'이 아니라 '낮은 소득'.
RISK_TEXT = {  # (위험 요인 설명, 개선 방법) — 이 변수가 위험을 높였을 때
    "overdue_count_6m": (lambda v: f"최근 6개월 연체 {int(v)}회", "3~6개월간 연체 없이 거래 유지"),
    "annual_income": (lambda v: f"연 소득 {v:,.0f}만원 (심사 기준 대비 낮음)",
                      "추가 소득 증빙 또는 신청 금액 축소"),
    "debt_ratio": (lambda v: f"소득 대비 부채 비율 {v*100:.0f}%", "기존 부채 일부 상환으로 부채 비율 50% 이하 유지"),
    "spending_score": (lambda v: f"소비 점수 {int(v)}", "소득 대비 소비 규모 관리"),
    "credit_card_count": (lambda v: f"보유 신용카드 {int(v)}장", "사용하지 않는 카드 정리"),
    "age": (lambda v: f"나이 {int(v)}세", None),  # 고객이 바꿀 수 없으므로 개선 방법을 안내하지 않음
}
STRENGTH_TEXT = {  # 이 변수가 위험을 낮췄을 때
    "overdue_count_6m": lambda v: "최근 연체 이력 없음" if v == 0 else f"적은 연체 횟수({int(v)}회)",
    "annual_income": lambda v: f"안정적인 연 소득({v:,.0f}만원)",
    "debt_ratio": lambda v: f"낮은 부채 비율({v*100:.0f}%)",
    "spending_score": lambda v: f"소비 점수 {int(v)}",
    "credit_card_count": lambda v: f"보유 신용카드 {int(v)}장",
    "age": lambda v: f"나이 {int(v)}세",
}


def customer_message(shap_values, row, rejected, min_effect=0.01, top_n=2):
    """고객 1명의 SHAP 값(연체 확률 단위)과 입력값으로 고객 안내 문구를 만듭니다.

    거절: 위험을 가장 크게 높인 변수(최대 top_n개)를 사유로, 그 변수의 개선 방법을 함께 안내합니다.
    승인: 위험을 가장 크게 낮춘 변수를 강점으로 안내하고, 위험을 높인 변수가 있으면 주의 사항으로 덧붙입니다.
    min_effect(1%p)보다 작은 기여는 사유로 쓰지 않습니다.
    """
    contrib = sorted(zip(FEATURES, shap_values), key=lambda t: -abs(t[1]))
    risks = [(f, v) for f, v in contrib if v > min_effect][:top_n]
    strengths = [(f, v) for f, v in contrib if v < -min_effect][:top_n]

    if rejected:
        if not risks:
            return "심사 결과 승인이 어렵습니다. 여러 요인이 조금씩 위험을 높였습니다."
        reasons = ", ".join(RISK_TEXT[f][0](row[f]) for f, _ in risks)
        tips = [RISK_TEXT[f][1] for f, _ in risks if RISK_TEXT[f][1]]
        msg = f"심사 결과 승인이 어렵습니다. 주된 사유: {reasons}."
        if tips:
            msg += f" 개선 방법: {' / '.join(tips)}. 개선 후 재심사를 신청하시면 승인 가능성이 높아집니다."
        return msg

    if strengths:
        msg = f"승인 기준을 충족합니다. 확인된 강점: {', '.join(STRENGTH_TEXT[f](row[f]) for f, _ in strengths)}."
    else:
        msg = "승인 기준을 충족합니다."
    if risks:
        msg += f" 관리가 필요한 부분: {', '.join(RISK_TEXT[f][0](row[f]) for f, _ in risks)}."
    return msg
