"""
app.py
======
보너스 1: 고객 정보를 입력하면 연체(거절) 확률, 페르소나, SHAP 판정 사유를 보여주는 Streamlit 대시보드입니다.
analysis_shap.py와 같은 model_utils.train_model()로 같은 모델을 학습합니다 (시드 42, 몇 초 소요).

사용법:
    streamlit run app.py
"""

import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from analysis_clustering import name_personas
from model_utils import (FEATURE_KR, FEATURES, REJECT_THRESHOLD, customer_message, load_data,
                         train_model)
from plot_style import use_korean_font

st.set_page_config(page_title="대출 심사 설명 대시보드", layout="wide")
use_korean_font()


@st.cache_resource
def build():
    """모델, SHAP Explainer, 군집 모델을 한 번만 만들고 재사용합니다."""
    df = load_data()
    model, *_ = train_model(df, seed=42)
    explainer = shap.TreeExplainer(model)
    scaler = StandardScaler().fit(df[FEATURES])
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(scaler.transform(df[FEATURES]))
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    return df, model, explainer, scaler, km, name_personas(centers)


@st.cache_resource
def plot_lock():
    """슬라이더를 빠르게 움직이면 재실행이 겹쳐 pyplot 전역 그림이 섞이므로, 그리기를 직렬화합니다."""
    return threading.Lock()


df, model, explainer, scaler, km, persona_names = build()

st.title("대출 심사 설명 대시보드")
st.caption("고객 정보를 입력하면 연체 확률(거절 여부), 고객 페르소나, 그리고 '왜 그런 판정인지'를 SHAP으로 설명합니다.")

with st.sidebar:
    st.header("고객 정보 입력")
    age = st.slider("나이", 20, 69, 45)
    income = st.number_input("연 소득 (만원)", 1500, 12000, 5000, step=100)
    spending = st.slider("소비 점수", 1, 99, 50)
    debt = st.slider("부채 비율 (소득 대비)", 0.0, 1.0, 0.5, step=0.01)
    cards = st.slider("보유 신용카드 수", 1, 9, 5)
    overdue = st.slider("최근 6개월 연체 횟수", 0, 5, 0)

x = pd.DataFrame([[age, income, spending, debt, cards, overdue]], columns=FEATURES)
prob = float(model.predict_proba(x)[0, 1])
persona = persona_names[int(km.predict(scaler.transform(x))[0])]
rejected = prob >= REJECT_THRESHOLD

col1, col2, col3 = st.columns(3)
col1.metric("연체 예측 확률", f"{prob*100:.1f}%")
col2.metric("심사 판정", "거절" if rejected else "승인",
            delta="고위험" if rejected else "저위험", delta_color="inverse" if rejected else "normal")
col3.markdown(f"<p style='font-size:0.875rem;margin-bottom:0'>고객 페르소나</p>"
              f"<p style='font-size:1.6rem;margin-top:0.2rem'>{persona}</p>", unsafe_allow_html=True)

exp = explainer(x)
values = exp.values[0, :, 1]
explanation = shap.Explanation(values=values, base_values=exp.base_values[0, 1],
                               data=x.values[0], feature_names=[FEATURE_KR[f] for f in FEATURES])

left, right = st.columns([3, 2])
with left:
    st.subheader("판정 근거 (SHAP Waterfall)")
    with plot_lock():  # 재실행이 겹쳐도 그림이 섞이지 않도록 그리기를 직렬화
        plt.close("all")
        shap.plots.waterfall(explanation, max_display=7, show=False)
        fig = plt.gcf()
        for t in fig.findobj(matplotlib.text.Text):  # 한글 폰트에 없는 유니코드 마이너스 교체
            t.set_text(t.get_text().replace("\u2212", "-"))
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
with right:
    st.subheader("설명 문장")
    order = np.argsort(-np.abs(values))
    up = [f"**{FEATURE_KR[FEATURES[i]]}** ({values[i]*100:+.1f}%p)" for i in order if values[i] > 0.01]
    down = [f"**{FEATURE_KR[FEATURES[i]]}** ({values[i]*100:+.1f}%p)" for i in order if values[i] < -0.01]
    st.write(f"모든 고객의 평균 예측({explanation.base_values*100:.0f}%)에서 출발하여:")
    st.write("- 위험을 **높인** 요인: " + (", ".join(up) if up else "없음"))
    st.write("- 위험을 **낮춘** 요인: " + (", ".join(down) if down else "없음"))
    message = customer_message(values, x.iloc[0], rejected)  # 이 고객의 SHAP 값으로 사유 생성
    (st.warning if rejected else st.success)("고객 안내 예시: " + message)

st.divider()
st.caption("참고: 모델은 class_weight=balanced로 학습되어 확률이 실제 연체율보다 높게 나오는 경향이 있습니다 "
           "(기준값 약 50%). 판정 순위(누가 더 위험한가)는 신뢰할 수 있으나 확률의 절대값은 보정되지 않았습니다.")
