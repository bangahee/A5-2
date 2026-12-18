"""
drift_monitor.py
================
데이터 드리프트 모니터링 예시: 고객 분포가 바뀌면 군집과 SHAP 설명이 어떻게 달라지는지 확인합니다.
analysis_clustering.py, analysis_shap.py와 같은 군집 모델·분류 모델(시드 42)을 다시 만들어 사용합니다.

두 부분으로 구성됩니다.
    A) 기준선: 학습 데이터 vs 테스트 데이터의 PSI(Population Stability Index).
       같은 분포에서 나눈 데이터이므로 모든 PSI가 0에 가까워야 정상입니다.
    B) 스트레스 테스트: 테스트 세트 "복사본"의 연 소득만 -10%, -20% 낮춘 가상 시나리오
       (예: 경기 침체). 학습 데이터와 finance_data.csv는 바꾸지 않으며, 모델 학습에도 쓰지 않습니다.
       → 소득 PSI, 평균 연체 확률, 거절률, 소득 SHAP, 페르소나 배정 비율의 변화를 측정합니다.

PSI 해석 기준 (금융권 관행):
    PSI < 0.1      안정
    0.1 ~ 0.25     주의 (원인 조사)
    PSI ≥ 0.25     심각 (재학습 검토)

생성 파일:
    figures/drift_income_scenarios.png, reports/drift_log.txt

사용법:
    python drift_monitor.py
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from analysis_clustering import PERSONA_COLORS, name_personas
from model_utils import FEATURE_KR, FEATURES, REJECT_THRESHOLD, load_data, train_model
from plot_style import use_korean_font

SCENARIOS = {"기준 (변화 없음)": 1.0, "소득 -10%": 0.9, "소득 -20%": 0.8}
PERSONA_ORDER = ["저부채 우량군", "고부채 청년층", "고부채 장년층", "연체 경험 위험군"]
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def psi(expected, actual, bins=10):
    """PSI = Σ (실제 비율 - 기준 비율) × ln(실제 비율 / 기준 비율).

    구간은 기준(expected) 데이터의 분위수로 정하므로 기준 데이터에서는 각 구간에 약 10%씩 들어갑니다.
    이산형 변수(연체 횟수 등)는 고유값 자체를 구간으로 씁니다.
    """
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if len(np.unique(expected)) <= bins:
        cats = np.unique(np.concatenate([expected, actual]))
        e = np.array([(expected == c).mean() for c in cats])
        a = np.array([(actual == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_level(value):
    return "안정" if value < 0.1 else ("주의" if value < 0.25 else "심각")


def main():
    parser = argparse.ArgumentParser(description="데이터 드리프트 모니터링 예시")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    args = parser.parse_args()

    use_korean_font()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = load_data()
    model, X_train, X_test, _, _ = train_model(df, seed=args.seed)
    explainer = shap.TreeExplainer(model)

    # 군집 모델은 analysis_clustering.py와 같은 조건(전체 데이터, 시드 42)으로 학습하고 이후 고정
    scaler = StandardScaler().fit(df[FEATURES])
    km = KMeans(n_clusters=4, n_init=10, random_state=args.seed).fit(scaler.transform(df[FEATURES]))
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    names = name_personas(centers)

    # ---- A. 기준선 PSI: 학습 vs 테스트 ----
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    log("[A. 기준선] 학습 데이터 대비 테스트 데이터의 PSI (같은 분포이므로 모두 '안정'이어야 정상)")
    for f in FEATURES:
        v = psi(X_train[f], X_test[f])
        log(f"  {FEATURE_KR[f]:<12s} PSI {v:.4f} ({psi_level(v)})")
    v = psi(p_train, p_test)
    log(f"  {'예측 연체 확률':<12s} PSI {v:.4f} ({psi_level(v)})")

    # ---- B. 소득 하락 스트레스 테스트 ----
    log("\n[B. 스트레스 테스트] 테스트 세트 복사본의 연 소득만 낮춘 가상 시나리오 (학습에는 사용하지 않음)")
    rows, income_samples, shares = [], {}, {}
    for label, factor in SCENARIOS.items():
        Xs = X_test.copy()
        Xs["annual_income"] = (Xs["annual_income"] * factor).round(0)
        prob = model.predict_proba(Xs)[:, 1]
        sv = explainer(Xs).values[:, :, 1]
        income_shap = sv[:, FEATURES.index("annual_income")]
        persona = pd.Series(km.predict(scaler.transform(Xs[FEATURES]))).map(names)
        share = persona.value_counts(normalize=True).reindex(PERSONA_ORDER).fillna(0)
        rows.append({
            "시나리오": label,
            "소득 PSI": psi(X_train["annual_income"], Xs["annual_income"]),
            "예측 확률 PSI": psi(p_train, prob),
            "평균 연체 확률": prob.mean(),
            "거절률": (prob >= REJECT_THRESHOLD).mean(),
            "소득 SHAP 평균": income_shap.mean(),
            "소득이 위험 요인인 고객 비율": (income_shap > 0).mean(),
        })
        # 거절 고객의 사유 1순위(가장 크게 위험을 높인 변수) 분포 — 대시보드 안내 문구의 첫 사유와 같음
        rejected = prob >= REJECT_THRESHOLD
        top_reason = pd.Series(np.array(FEATURES)[sv[rejected].argmax(axis=1)]).map(FEATURE_KR)
        rows[-1]["거절 사유 1순위"] = top_reason.value_counts().to_dict()
        income_samples[label] = Xs["annual_income"].to_numpy()
        shares[label] = share
    result = pd.DataFrame(rows).set_index("시나리오")
    share_df = pd.DataFrame(shares).T

    for label, r in result.iterrows():
        log(f"  {label:<10s} | 소득 PSI {r['소득 PSI']:.3f} ({psi_level(r['소득 PSI'])}) | "
            f"예측 확률 PSI {r['예측 확률 PSI']:.3f} ({psi_level(r['예측 확률 PSI'])}) | "
            f"평균 연체 확률 {r['평균 연체 확률']*100:.1f}% | 거절률 {r['거절률']*100:.1f}% | "
            f"소득 SHAP 평균 {r['소득 SHAP 평균']:+.3f} | 소득이 위험 요인인 고객 {r['소득이 위험 요인인 고객 비율']*100:.1f}%")
    log("\n  거절 고객의 사유 1순위 분포 (SHAP이 가장 큰 양수인 변수):")
    for label, r in result.iterrows():
        n = sum(r["거절 사유 1순위"].values())
        log(f"  {label:<10s} | 거절 {n}명 | " + " | ".join(
            f"{k} {v}명 ({v/n*100:.1f}%)" for k, v in r["거절 사유 1순위"].items()))
    log("\n  페르소나 배정 비율 (군집 모델과 스케일러는 기준 데이터로 고정):")
    for label, share in share_df.iterrows():
        log(f"  {label:<10s} | " + " | ".join(f"{p} {share[p]*100:.1f}%" for p in PERSONA_ORDER))

    # ---- 그림 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = np.linspace(1500, 11500, 41)
    for (label, inc), color in zip(income_samples.items(), ("#636363", "#fd8d3c", "#d62728")):
        axes[0].hist(inc, bins=bins, histtype="step", lw=2, color=color,
                     label=f"{label} (PSI {result.loc[label, '소득 PSI']:.2f})")
    axes[0].axvline(3400, color="gray", ls="--", lw=1)
    axes[0].text(1600, axes[0].get_ylim()[1] * 0.97, "점선: 소득 SHAP이 +로 바뀌는\n지점 (약 3,400만원)", fontsize=8,
                 va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    axes[0].set(title="연 소득 분포 변화", xlabel="연 소득 (만원)", ylabel="고객 수")
    axes[0].legend(fontsize=8)

    x = np.arange(len(result))
    w = 0.38
    b1 = axes[1].bar(x - w / 2, result["거절률"] * 100, w, label="거절률 (확률 ≥ 0.5)", color="#d62728")
    b2 = axes[1].bar(x + w / 2, result["소득이 위험 요인인 고객 비율"] * 100, w,
                     label="소득 SHAP이 양수인 고객 비율", color="#fd8d3c")
    axes[1].bar_label(b1, fmt="%.1f%%", fontsize=8)
    axes[1].bar_label(b2, fmt="%.1f%%", fontsize=8)
    axes[1].set_xticks(x, result.index)
    axes[1].set(title="모델 판정과 SHAP 설명의 변화", ylabel="비율 (%)")
    axes[1].legend(fontsize=8)

    bottom = np.zeros(len(share_df))
    for p in PERSONA_ORDER:
        vals = share_df[p].to_numpy() * 100
        axes[2].bar(share_df.index, vals, bottom=bottom, color=PERSONA_COLORS[p], label=p)
        for i, (b, v) in enumerate(zip(bottom, vals)):
            axes[2].text(i, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
        bottom += vals
    axes[2].set(title="페르소나 배정 비율 (군집 모델 고정)", ylabel="비율 (%)")
    axes[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("데이터 드리프트 스트레스 테스트: 고객 소득이 줄면 판정·설명·페르소나가 어떻게 바뀌는가 (테스트 세트 복사본)")
    fig.tight_layout()
    fig.savefig("figures/drift_income_scenarios.png", dpi=150)
    plt.close(fig)

    with open("reports/drift_log.txt", "w", encoding="utf-8") as fp:
        fp.write("\n".join(LOG) + "\n")
    print("\n저장 완료: figures/drift_income_scenarios.png, reports/drift_log.txt")


if __name__ == "__main__":
    main()
