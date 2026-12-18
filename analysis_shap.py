"""
analysis_shap.py
================
2단계: 연체 예측 모델이 "왜 그런 판정을 했는지" SHAP으로 설명합니다.
analysis_clustering.py를 먼저 실행해야 합니다 (군집 라벨과 대표 고객을 사용).

흐름:
    1) Random Forest 학습 (model_utils.py) 및 테스트 성능 기록
    2) TreeExplainer로 테스트 세트 2,000건의 SHAP 값 계산 (KernelExplainer는 사용하지 않음)
    3) Global: Summary Plot (beeswarm) + 평균 |SHAP| 막대그래프
    3-1) 변수 중요도 계산 방식 비교: Random Forest 불순도 기반(MDI) vs 순열 중요도 vs 평균 |SHAP|
    4) Local: 군집별 대표 고객의 Waterfall Plot (승인 1건, 거절 1건 + 나머지 군집)
    5) Dependence Plot: Summary 상위 변수 2개 + 비즈니스 의미가 큰 변수 1개
    6) 군집(페르소나)별 평균 SHAP 기여도 비교

SHAP 값의 단위:
    scikit-learn Random Forest의 TreeExplainer 출력은 "연체(1) 예측 확률" 단위입니다.
    예) SHAP +0.20 = 그 변수 때문에 연체 확률이 20%p 올라감.

생성 파일:
    figures/shap_summary.png, figures/shap_importance_bar.png, figures/importance_comparison.png,
    figures/shap_waterfall_reject.png, figures/shap_waterfall_approve.png,
    figures/shap_waterfall_<페르소나>.png, figures/shap_force_reject.html,
    figures/shap_dependence_<변수>.png, figures/shap_by_persona.png,
    reports/shap_log.txt, reports/local_cases.csv, reports/importance_comparison.csv

사용법:
    python analysis_shap.py              # 기본 시드 42
"""

import argparse
import os
import warnings

import matplotlib
import matplotlib.text

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from model_utils import FEATURE_KR, FEATURES, REJECT_THRESHOLD, load_data, train_model
from plot_style import use_korean_font

PERSONA_FILE_NAMES = {"저부채 우량군": "prime", "고부채 청년층": "young_debt",
                      "고부채 장년층": "senior_debt", "연체 경험 위험군": "overdue_risk"}
BUSINESS_FEATURE = "debt_ratio"  # 대출 심사에서 직접 관리·조정할 수 있는 변수

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def kr_names(cols):
    return [FEATURE_KR[c] for c in cols]


def save_current(path):
    """현재 그래프를 저장합니다.

    shap은 음수 부호로 유니코드 마이너스(U+2212)를 직접 쓰는데, 한글 폰트에는 이 글리프가 없어
    네모나 다른 기호로 깨집니다. 저장 전에 모든 텍스트의 마이너스를 ASCII '-'로 바꾸고,
    Dependence Plot 색상 막대의 영어 변수명도 한국어로 바꿉니다.
    """
    fig = plt.gcf()
    for text in fig.findobj(matplotlib.text.Text):
        label = text.get_text()
        if "\u2212" in label:
            text.set_text(label.replace("\u2212", "-"))
        if label in FEATURE_KR:
            text.set_text(FEATURE_KR[label])
    fig.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def explain_row(explainer, x_row):
    """고객 1명의 SHAP Explanation (연체 클래스)을 반환합니다."""
    ex = explainer(x_row)
    return shap.Explanation(values=ex.values[0, :, 1], base_values=ex.base_values[0, 1],
                            data=x_row.values[0], feature_names=kr_names(FEATURES))


def describe_case(customer_id, persona, prob, exp):
    """Waterfall에 나온 기여도를 사람이 읽을 수 있는 문장으로 기록합니다."""
    verdict = "거절(고위험)" if prob >= REJECT_THRESHOLD else "승인(저위험)"
    log(f"  고객 #{customer_id} · {persona} → 연체 확률 {prob*100:.1f}% → {verdict}")
    log(f"     기준값(모든 고객 평균 예측) {exp.base_values:.3f}에서 시작")
    order = np.argsort(-np.abs(exp.values))
    for i in order:
        log(f"     {exp.feature_names[i]:<12s} = {exp.data[i]:>8,.2f} → SHAP {exp.values[i]:+.3f}")


def compare_importances(model, X_test, y_test, sv, seed):
    """세 가지 변수 중요도를 같은 축(합계 100%)으로 비교합니다.

    - MDI (model.feature_importances_): 학습 데이터에서 각 변수가 트리 분기로 지니 불순도를
      얼마나 줄였는지의 합. 방향(+/-)이 없고, 값의 종류가 많은 연속형 변수를 과대평가하는 편향이 있음.
    - 순열 중요도 (permutation_importance): 테스트 데이터에서 한 변수의 값을 섞었을 때 ROC-AUC가
      얼마나 떨어지는지. 모델 성능 관점의 중요도이며 역시 방향이 없음.
    - 평균 |SHAP|: 개별 예측을 변수별 기여도로 정확히 나눈 값(가법성)의 절댓값 평균.
      고객마다 방향과 크기를 함께 주므로 Local 설명과 같은 단위(연체 확률 %p)로 이어짐.
    """
    mdi = pd.Series(model.feature_importances_, index=FEATURES)
    perm = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=seed, n_jobs=-1)
    perm_mean = pd.Series(perm.importances_mean, index=FEATURES)
    perm_std = pd.Series(perm.importances_std, index=FEATURES)
    shap_abs = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)

    table = pd.DataFrame({
        "MDI": mdi / mdi.sum(),
        "순열 중요도": perm_mean.clip(lower=0) / perm_mean.clip(lower=0).sum(),
        "평균 |SHAP|": shap_abs / shap_abs.sum(),
    }).sort_values("평균 |SHAP|", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(table))
    colors = {"MDI": "#bdbdbd", "순열 중요도": "#fdae6b", "평균 |SHAP|": "#3182bd"}
    for i, col in enumerate(table.columns):
        bars = ax.bar(x + (i - 1) * 0.27, table[col] * 100, width=0.27, label=col, color=colors[col])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=1)
    ax.set_xticks(x, kr_names(table.index))
    ax.set_ylabel("중요도 비율 (%, 방식별 합계 100%)")
    ax.set_title("변수 중요도 계산 방식 비교: RF 불순도(MDI) vs 순열 중요도 vs 평균 |SHAP|")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/importance_comparison.png", dpi=150)
    plt.close(fig)

    log("\n[변수 중요도 비교] (각 방식의 합계를 100%로 정규화)")
    log(f"  {'변수':<12s} | {'MDI':>6s} | {'순열(AUC 감소)':>16s} | {'평균|SHAP|':>9s} | 순위(MDI/순열/SHAP)")
    ranks = table.rank(ascending=False).astype(int)
    for f, row in table.iterrows():
        log(f"  {FEATURE_KR[f]:<12s} | {row['MDI']*100:5.1f}% | "
            f"{row['순열 중요도']*100:5.1f}% (ΔAUC {perm_mean[f]:.4f}±{perm_std[f]:.4f}) | "
            f"{row['평균 |SHAP|']*100:5.1f}% | {ranks.loc[f, 'MDI']}/{ranks.loc[f, '순열 중요도']}/{ranks.loc[f, '평균 |SHAP|']}")
    table.round(4).to_csv("reports/importance_comparison.csv", encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="SHAP 모델 해석")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    args = parser.parse_args()

    use_korean_font()
    # shap 내부 레이아웃 계산 중 유니코드 마이너스 경고가 나오지만, 저장 전에 save_current()에서 교체됨
    warnings.filterwarnings("ignore", message="Glyph 8722")
    # shap의 dependence_plot은 점 배치에 numpy 전역 난수를 쓰므로 고정 (그림 재현성).
    # summary_plot은 rng 인자를 지원하므로 아래에서 직접 넘김
    np.random.seed(args.seed)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    if not os.path.exists("reports/cluster_labels.csv"):
        raise SystemExit("reports/cluster_labels.csv가 없습니다. 먼저 python analysis_clustering.py를 실행하세요.")

    log(f"라이브러리 버전: scikit-learn {sklearn.__version__}, shap {shap.__version__}")
    df = load_data()
    labels = pd.read_csv("reports/cluster_labels.csv", index_col="customer_id")
    reps = pd.read_csv("reports/cluster_representatives.csv")
    df = df.join(labels)

    # ---- 1. 모델 학습 및 성능 ----
    model, X_train, X_test, y_train, y_test = train_model(df, seed=args.seed)
    prob_test = model.predict_proba(X_test)[:, 1]
    pred_test = (prob_test >= REJECT_THRESHOLD).astype(int)
    log(f"\n[모델] RandomForestClassifier (트리 200개, max_depth 8, class_weight=balanced)")
    log(f"  입력 변수: {', '.join(FEATURES)} (credit_score는 정답 누수 방지를 위해 제외)")
    log(f"  학습 {len(X_train):,}건 / 테스트 {len(X_test):,}건 (층화 분할, 연체 비율 {y_test.mean()*100:.1f}%)")
    log(f"  테스트 성능 (임계값 {REJECT_THRESHOLD}): 정확도 {accuracy_score(y_test, pred_test):.3f} | "
        f"정밀도 {precision_score(y_test, pred_test):.3f} | 재현율 {recall_score(y_test, pred_test):.3f} | "
        f"F1 {f1_score(y_test, pred_test):.3f} | ROC-AUC {roc_auc_score(y_test, prob_test):.3f}")

    # ---- 2. SHAP 값 계산 (TreeExplainer) ----
    explainer = shap.TreeExplainer(model)
    shap_exp = explainer(X_test)  # 값의 모양: (2000, 6, 2) → 마지막 축 1 = 연체 클래스
    sv = shap_exp.values[:, :, 1]
    base = float(np.atleast_1d(explainer.expected_value)[1])
    log(f"\n[SHAP] TreeExplainer, 테스트 세트 {len(X_test):,}건 (가이드 권장 1,000~2,000건)")
    log(f"  기준값(expected value) = {base:.3f} "
        f"(class_weight=balanced 때문에 실제 연체율 12%가 아닌 약 0.5에서 시작)")
    check = np.abs(base + sv.sum(axis=1) - prob_test).max()
    log(f"  가법성 검증: |기준값 + SHAP 합 - 예측 확률|의 최댓값 = {check:.2e}")

    # ---- 3. Global: Summary Plot ----
    X_test_kr = X_test.rename(columns=FEATURE_KR)
    shap.summary_plot(sv, X_test_kr, show=False, plot_size=(9, 5), rng=np.random.default_rng(args.seed))
    plt.title("SHAP Summary Plot: 변수별 연체 확률 기여도 (점 1개 = 고객 1명)")
    plt.xlabel("SHAP 값 (+: 연체 확률 상승 / -: 하락)")
    save_current("figures/shap_summary.png")

    shap.summary_plot(sv, X_test_kr, plot_type="bar", show=False, plot_size=(8, 4),
                      rng=np.random.default_rng(args.seed))
    plt.title("전체 변수 중요도 (평균 |SHAP|)")
    plt.xlabel("평균 |SHAP| (연체 확률에 미치는 평균 영향 크기)")
    save_current("figures/shap_importance_bar.png")

    importance = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    log("\n[Global] 평균 |SHAP| 순위 및 방향 (변수값과 SHAP의 상관계수: +면 값이 클수록 위험)")
    for rank, (f, v) in enumerate(importance.items(), 1):
        corr = np.corrcoef(X_test[f], sv[:, FEATURES.index(f)])[0, 1]
        log(f"  {rank}. {FEATURE_KR[f]:<12s} 평균|SHAP| {v:.4f} | 방향 상관 {corr:+.2f}")

    # ---- 3-1. 변수 중요도 계산 방식 비교 ----
    compare_importances(model, X_test, y_test, sv, args.seed)

    # ---- 4. Local: 군집 대표 고객 Waterfall ----
    log("\n[Local] 군집별 대표 고객의 예측 근거 (Waterfall Plot)")
    case_rows = []
    for _, r in reps.iterrows():
        cid, persona = int(r["customer_id"]), r["persona"]
        x_row = df.loc[[cid], FEATURES]
        prob = float(model.predict_proba(x_row)[0, 1])
        exp = explain_row(explainer, x_row)
        describe_case(cid, persona, prob, exp)
        shap.plots.waterfall(exp, max_display=7, show=False)
        verdict = "거절" if prob >= REJECT_THRESHOLD else "승인"
        plt.title(f"고객 #{cid} · {persona}: 연체 확률 {prob*100:.1f}% → {verdict}")
        save_current(f"figures/shap_waterfall_{PERSONA_FILE_NAMES.get(persona, persona)}.png")
        case_rows.append({"customer_id": cid, "persona": persona, "overdue_prob": round(prob, 4),
                          "verdict": verdict, "in_test_set": cid in X_test.index,
                          **{f"shap_{f}": round(v, 4) for f, v in zip(FEATURES, exp.values)}})
    cases = pd.DataFrame(case_rows)

    # 대표 승인/거절 케이스: 거절 = 확률 최고, 승인 = 확률 최저인 대표 고객
    reject = cases.loc[cases["overdue_prob"].idxmax()]
    approve = cases.loc[cases["overdue_prob"].idxmin()]
    if reject["overdue_prob"] < REJECT_THRESHOLD:
        raise SystemExit("대표 고객 중 거절(확률 0.5 이상) 케이스가 없습니다. 군집 결과를 확인하세요.")
    for kind, row in (("reject", reject), ("approve", approve)):
        cid = int(row["customer_id"])
        exp = explain_row(explainer, df.loc[[cid], FEATURES])
        shap.plots.waterfall(exp, max_display=7, show=False)
        label = "거절 케이스" if kind == "reject" else "승인 케이스"
        plt.title(f"[{label}] 고객 #{cid} · {row['persona']}: 연체 확률 {row['overdue_prob']*100:.1f}%")
        save_current(f"figures/shap_waterfall_{kind}.png")
    log(f"  → 거절 케이스: 고객 #{int(reject['customer_id'])} ({reject['persona']}), "
        f"승인 케이스: 고객 #{int(approve['customer_id'])} ({approve['persona']})")

    # 거절 케이스는 Force Plot HTML로도 저장 (브라우저에서 열어 확인)
    cid = int(reject["customer_id"])
    exp = explain_row(explainer, df.loc[[cid], FEATURES])
    force = shap.force_plot(exp.base_values, exp.values, df.loc[cid, FEATURES].round(2).values,
                            feature_names=exp.feature_names)
    shap.save_html("figures/shap_force_reject.html", force)
    cases.to_csv("reports/local_cases.csv", index=False, encoding="utf-8-sig")

    # ---- 5. Dependence Plot ----
    top2 = list(importance.index[:2])
    dep_features = top2 + ([BUSINESS_FEATURE] if BUSINESS_FEATURE not in top2 else [importance.index[2]])
    log(f"\n[Dependence] 상위 변수 {', '.join(kr_names(top2))} + 비즈니스 변수 {FEATURE_KR[dep_features[2]]}")
    for f in dep_features:
        shap.dependence_plot(f, sv, X_test, interaction_index="auto", show=False)
        fig = plt.gcf()
        fig.set_size_inches(7.5, 5)
        ax = plt.gca()
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel(FEATURE_KR[f])
        ax.set_ylabel(f"SHAP 값 ({FEATURE_KR[f]})")
        ax.set_title(f"Dependence Plot: {FEATURE_KR[f]} 변화에 따른 연체 확률 기여도")
        save_current(f"figures/shap_dependence_{f}.png")
        # 구간별 평균 SHAP을 기록하여 README 해석의 근거로 사용
        col = sv[:, FEATURES.index(f)]
        bins = pd.qcut(X_test[f], q=5, duplicates="drop") if X_test[f].nunique() > 6 else X_test[f]
        table = pd.Series(col, index=X_test.index).groupby(bins, observed=True).agg(["mean", "count"])
        log(f"  {FEATURE_KR[f]} 구간별 평균 SHAP:")
        for interval, row in table.iterrows():
            log(f"     {str(interval):<22s} 평균 SHAP {row['mean']:+.3f} (n={int(row['count'])})")

    # ---- 6. 페르소나별 평균 SHAP ----
    persona_test = df.loc[X_test.index, "persona"]
    by_persona = pd.DataFrame(sv, columns=FEATURES, index=X_test.index).groupby(persona_test).mean()
    by_persona = by_persona.loc[[p for p in PERSONA_FILE_NAMES if p in by_persona.index]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    by_persona[importance.index].rename(columns=FEATURE_KR).plot.barh(ax=ax, width=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("평균 SHAP 값 (+: 연체 확률 상승)")
    ax.set_ylabel("")
    ax.set_title("페르소나별 평균 SHAP 기여도: 군집마다 '위험해지는 이유'가 다름")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/shap_by_persona.png", dpi=150)
    plt.close(fig)
    log("\n[페르소나별 평균 SHAP 및 평균 예측 연체 확률] (테스트 세트)")
    mean_prob = pd.Series(prob_test, index=X_test.index).groupby(persona_test).mean()
    for p, row in by_persona.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        log(f"  {p:<10s} 평균 예측 확률 {mean_prob[p]*100:5.1f}% | 주요 기여: "
            + ", ".join(f"{FEATURE_KR[f]} {row[f]:+.3f}" for f in top))

    with open("reports/shap_log.txt", "w", encoding="utf-8") as fp:
        fp.write("\n".join(LOG) + "\n")
    print("\n저장 완료: figures/shap_*.png, figures/shap_force_reject.html, "
          "reports/shap_log.txt, reports/local_cases.csv")


if __name__ == "__main__":
    main()
