"""
analysis_clustering.py
======================
1단계: 고객 군집화로 페르소나("누구인가")를 도출합니다.

흐름:
    1) finance_data.csv에서 타겟 변수(credit_score, is_overdue)를 제외한 입력 변수 6개만 사용
    2) StandardScaler로 스케일링 (K-Means는 거리 기반이므로 단위가 큰 소득이 지배하지 않도록)
    3) K=2~10에 대해 Elbow(Inertia)와 Silhouette Score를 계산하여 K 선정
    4) 선정한 K로 K-Means 학습 → PCA 2차원 산점도 (설명된 분산 비율 표시)
    4-1) 보조 PCA: 누적 설명 분산(정보 손실)과 PC3(연체 횟수 축)을 포함한 투영
    4-2) 안정성 점검: 시드 0~19, n_init 10/50으로 재학습하여 같은 해에 도달하는지 확인
    5) 군집별 통계 요약, 규칙 기반 페르소나 이름 부여, 군집별 대표 고객(중심에 가장 가까운 고객) 선정

생성 파일:
    figures/elbow_silhouette.png, figures/pca_clusters.png, figures/pca_clusters_pc3.png,
    figures/cluster_profile.png
    reports/clustering_log.txt, reports/cluster_summary.csv, reports/cluster_labels.csv,
    reports/cluster_representatives.csv

사용법:
    python analysis_clustering.py            # 기본: K=4, 시드 42
    python analysis_clustering.py --k 5      # 다른 K로 실행
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from plot_style import use_korean_font

DATA_PATH = "finance_data.csv"
FEATURES = ["age", "annual_income", "spending_score", "debt_ratio",
            "credit_card_count", "overdue_count_6m"]
TARGETS = ["credit_score", "is_overdue"]  # 군집화에는 사용하지 않음 (사후 검증용)
FEATURE_KR = {"age": "나이", "annual_income": "연 소득(만원)", "spending_score": "소비 점수",
              "debt_ratio": "부채 비율", "credit_card_count": "신용카드 수",
              "overdue_count_6m": "6개월 연체 횟수", "credit_score": "신용 점수",
              "is_overdue": "실제 연체율"}
K_RANGE = range(2, 11)
SILHOUETTE_SAMPLE = 5000  # 1만 건 전체의 실루엣 계산은 O(n^2)이므로 샘플로 계산
PERSONA_COLORS = {"저부채 우량군": "#2ca02c", "고부채 청년층": "#1f77b4",
                  "고부채 장년층": "#ff7f0e", "연체 경험 위험군": "#d62728"}

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def name_personas(centers):
    """군집 중심(원래 단위)을 보고 규칙으로 페르소나 이름을 붙입니다.

    K-Means의 군집 번호는 시드에 따라 바뀔 수 있으므로 번호가 아니라 특징으로 이름을 정합니다.
    (K=4 기준 규칙이며, 다른 K에서는 '군집 n'으로 표시합니다.)
    """
    names = {c: f"군집 {c}" for c in centers.index}
    if len(centers) != 4:
        return names
    remaining = list(centers.index)
    risky = centers.loc[remaining, "overdue_count_6m"].idxmax()
    names[risky] = "연체 경험 위험군"
    remaining.remove(risky)
    prime = centers.loc[remaining, "debt_ratio"].idxmin()
    names[prime] = "저부채 우량군"
    remaining.remove(prime)
    older = centers.loc[remaining, "age"].idxmax()
    names[older] = "고부채 장년층"
    remaining.remove(older)
    names[remaining[0]] = "고부채 청년층"
    return names


def choose_k(X, seed):
    """K=2~10의 Inertia와 Silhouette Score를 계산하고 그래프로 저장합니다."""
    inertias, silhouettes = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, km.labels_, sample_size=SILHOUETTE_SAMPLE,
                                            random_state=seed))
    return inertias, silhouettes


def plot_elbow_silhouette(inertias, silhouettes, k_chosen):
    ks = list(K_RANGE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ks, inertias, "o-", color="#1f77b4")
    axes[0].axvline(k_chosen, color="gray", ls="--", lw=1)
    axes[0].set(title="Elbow Method (Inertia)", xlabel="군집 수 K", ylabel="Inertia (군집 내 제곱합)")
    axes[1].plot(ks, silhouettes, "o-", color="#d62728")
    axes[1].axvline(k_chosen, color="gray", ls="--", lw=1, label=f"선정 K={k_chosen}")
    axes[1].set(title="Silhouette Score", xlabel="군집 수 K", ylabel="Silhouette Score")
    axes[1].set_ylim(0, max(silhouettes) * 1.6)
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(ks)
        ax.grid(alpha=0.3)
    fig.suptitle("최적 군집 수(K) 선정: Silhouette 우선, Elbow 보조, 페르소나 해석 가능성 최종 고려")
    fig.tight_layout()
    fig.savefig("figures/elbow_silhouette.png", dpi=150)
    plt.close(fig)


def plot_pca(X, labels, names, centers_scaled, seed):
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)
    evr = pca.explained_variance_ratio_
    C = pca.transform(centers_scaled)

    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(names):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.45,
                   color=PERSONA_COLORS.get(names[c]), label=f"{names[c]} (n={m.sum():,})")
    ax.scatter(C[:, 0], C[:, 1], marker="X", s=220, c="black", edgecolors="white", label="군집 중심")
    ax.set_xlabel(f"PC1 (설명된 분산 {evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 (설명된 분산 {evr[1]*100:.1f}%)")
    ax.set_title(f"K-Means 군집 결과 PCA 2차원 시각화 (PC1+PC2 = {evr.sum()*100:.1f}% 설명)")
    legend = ax.legend(loc="upper left")
    for handle in legend.legend_handles:  # 범례 마커 크기를 통일
        handle.set_sizes([40])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/pca_clusters.png", dpi=150)
    plt.close(fig)
    return pca


def plot_pca_supplement(X, labels, names, centers_scaled, seed):
    """보조 PCA 시각화: 누적 설명 분산(정보 손실)과 PC3을 포함한 2차원 투영.

    PC1·PC2에는 연체 횟수가 거의 실리지 않아 연체 경험 위험군이 다른 군집과 겹쳐 보입니다.
    PC3은 연체 횟수(적재량 약 0.93)가 주도하므로 PC3 축을 쓰면 이 군집이 분리되어 보입니다.
    각 투영에서 같은 군집 라벨로 Silhouette을 계산해 시각적 분리 정도를 수치로 비교합니다.
    """
    pca = PCA(random_state=seed).fit(X)
    Z = pca.transform(X)
    C = pca.transform(centers_scaled)
    evr = pca.explained_variance_ratio_
    views = {"PC1×PC2": (0, 1), "PC1×PC3": (0, 2), "PC2×PC3": (1, 2)}
    view_sil = {v: silhouette_score(Z[:, list(ix)], labels, sample_size=SILHOUETTE_SAMPLE, random_state=seed)
                for v, ix in views.items()}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ks = np.arange(1, len(evr) + 1)
    axes[0].bar(ks, evr * 100, color="#9ecae1", label="개별 설명 분산")
    axes[0].plot(ks, np.cumsum(evr) * 100, "o-", color="#08519c", label="누적 설명 분산")
    for k, cum in zip(ks, np.cumsum(evr)):
        axes[0].text(k, cum * 100 + 2, f"{cum*100:.0f}%", ha="center", fontsize=9)
    axes[0].set(title="PCA 누적 설명 분산 (2차원 시각화의 정보 손실)", xlabel="주성분", ylabel="설명된 분산 (%)",
                ylim=(0, 110), xticks=ks, xticklabels=[f"PC{k}" for k in ks])
    axes[0].legend(loc="center right")
    axes[0].grid(alpha=0.3)

    for ax, view in zip(axes[1:], ("PC1×PC3", "PC2×PC3")):
        i, j = views[view]
        for c in sorted(names):
            m = labels == c
            ax.scatter(Z[m, i], Z[m, j], s=5, alpha=0.4, color=PERSONA_COLORS.get(names[c]), label=names[c])
        ax.scatter(C[:, i], C[:, j], marker="X", s=200, c="black", edgecolors="white", label="군집 중심")
        ax.set_xlabel(f"PC{i+1} (설명된 분산 {evr[i]*100:.1f}%)")
        ax.set_ylabel(f"PC{j+1} (설명된 분산 {evr[j]*100:.1f}%, 연체 횟수 중심)")
        ax.set_title(f"{view}: {evr[i]*100 + evr[j]*100:.1f}% 설명 · 투영 Silhouette {view_sil[view]:.3f}")
        legend = ax.legend(loc="upper right", fontsize=8)
        for handle in legend.legend_handles:
            handle.set_sizes([30])
        ax.grid(alpha=0.3)
    fig.suptitle(f"보조 PCA 시각화: PC3(연체 횟수)을 쓰면 연체 경험 위험군이 분리됨 "
                 f"(PC1×PC2 투영 Silhouette {view_sil['PC1×PC2']:.3f})")
    fig.tight_layout()
    fig.savefig("figures/pca_clusters_pc3.png", dpi=150)
    plt.close(fig)
    return pca, view_sil


def stability_check(X, ref_labels, k, overdue_mask, n_seeds=20):
    """군집 결과가 시드(초기 중심)에 얼마나 민감한지 점검합니다.

    K-Means는 초기 중심에 따라 서로 다른 국소 최적해에 도달할 수 있습니다. 시드 0~19로 다시 학습하여
    (1) 최종 결과와의 일치도(ARI ≥ 0.9이면 같은 해로 봄)와 Inertia 범위를, n_init=10(기본)과
    n_init=50(초기화 50회 중 최선)에서 비교하고, (2) 연체 경험 위험군이 항상 같은 고객인지 확인합니다.
    """
    results = {}
    for n_init in (10, 50):
        aris, inertias, risk_same = [], [], []
        for seed in range(n_seeds):
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
            aris.append(adjusted_rand_score(ref_labels, km.labels_))
            inertias.append(km.inertia_)
            # 연체 횟수 평균이 가장 큰 군집 = 연체 경험 위험군 (name_personas와 같은 규칙)
            risky = np.argmax([X[km.labels_ == c, FEATURES.index("overdue_count_6m")].mean() for c in range(k)])
            risk_same.append(np.array_equal(km.labels_ == risky, overdue_mask))
        results[n_init] = (np.array(aris), np.array(inertias), np.array(risk_same))
    return results


def plot_profile(summary, df):
    """군집별 평균이 전체 고객 평균에서 몇 표준편차 떨어져 있는지(z)를 히트맵으로 그립니다.

    전체 고객의 표준편차로 나누므로, 신용카드 수처럼 군집 간 차이가 작은 변수는 흰색에 가깝게 나옵니다.
    """
    cols = FEATURES + TARGETS
    z = (summary[cols] - df[cols].mean()) / df[cols].std()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(cols)), [FEATURE_KR[c] for c in cols], rotation=20)
    ax.set_yticks(range(len(z)), summary["persona"])
    for i in range(len(z)):
        for j, col in enumerate(cols):
            v = summary[col].iloc[i]
            txt = f"{v*100:.0f}%" if col == "is_overdue" else (f"{v:.2f}" if v < 10 else f"{v:,.0f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9)
    ax.set_title("군집별 평균 프로필 (색: 전체 평균 대비 표준편차 단위 차이 / 오른쪽 2열은 군집화에 쓰지 않은 사후 검증 값)",
                 fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, label="z (전체 평균 대비)")
    fig.tight_layout()
    fig.savefig("figures/cluster_profile.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="고객 군집화 분석")
    parser.add_argument("--k", type=int, default=4, help="최종 군집 수 (기본 4)")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    args = parser.parse_args()

    use_korean_font()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    log(f"데이터: {DATA_PATH} ({len(df):,}행)")
    log(f"결측치: {int(df.isna().sum().sum())}개 → 별도 처리 불필요")
    log(f"군집화 입력 변수 ({len(FEATURES)}개): {', '.join(FEATURES)}")
    log(f"제외한 타겟 변수: {', '.join(TARGETS)} (사후 검증에만 사용)")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    log("스케일링: StandardScaler (평균 0, 표준편차 1)\n")

    # ---- 1. K 선정 ----
    inertias, silhouettes = choose_k(X, args.seed)
    log("[K 선정] K | Inertia | Silhouette Score")
    for k, inertia, s in zip(K_RANGE, inertias, silhouettes):
        mark = "  ← 선정" if k == args.k else ""
        log(f"  K={k:<2d} | {inertia:>9,.0f} | {s:.4f}{mark}")
    best = list(K_RANGE)[int(np.argmax(silhouettes))]
    log(f"  Silhouette 최댓값: K={best} ({max(silhouettes):.4f}), "
        f"최솟값과의 차이: {max(silhouettes) - min(silhouettes):.4f}")
    plot_elbow_silhouette(inertias, silhouettes, args.k)

    # ---- 2. 최종 K-Means ----
    km = KMeans(n_clusters=args.k, n_init=10, random_state=args.seed).fit(X)
    labels = km.labels_
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    names = name_personas(centers)
    df["cluster"] = labels
    df["persona"] = df["cluster"].map(names)

    # ---- 3. PCA ----
    pca = plot_pca(X, labels, names, km.cluster_centers_, args.seed)
    evr = pca.explained_variance_ratio_
    log(f"\n[PCA] PC1 {evr[0]*100:.1f}% + PC2 {evr[1]*100:.1f}% = {evr.sum()*100:.1f}% 설명")
    loadings = pd.DataFrame(pca.components_.T, index=FEATURES, columns=["PC1", "PC2"]).round(3)
    log("  주성분 적재량 (PC는 원본 변수의 선형 결합이며 원본 변수 자체가 아님):")
    for line in loadings.to_string().splitlines():
        log("    " + line)

    pca_full, view_sil = plot_pca_supplement(X, labels, names, km.cluster_centers_, args.seed)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    log("\n[보조 PCA] 누적 설명 분산: " + " → ".join(f"PC{i+1} {c*100:.1f}%" for i, c in enumerate(cum)))
    log(f"  2차원 시각화의 정보 손실: PC1+PC2만 쓰면 분산의 {(1 - cum[1])*100:.1f}%를 버림")
    log("  전체 주성분 적재량:")
    full_loadings = pd.DataFrame(pca_full.components_.T, index=FEATURES,
                                 columns=[f"PC{i+1}" for i in range(len(FEATURES))]).round(3)
    for line in full_loadings.to_string().splitlines():
        log("    " + line)
    log("  투영별 Silhouette (같은 군집 라벨, 2차원 좌표 기준; 클수록 그림에서 잘 분리되어 보임):")
    for view, sil in view_sil.items():
        log(f"    {view}: {sil:.4f}")

    # ---- 3-1. 안정성 점검 ----
    if args.k == 4:
        overdue_mask = (df["overdue_count_6m"] >= 2).to_numpy()
        stab = stability_check(X, labels, args.k, overdue_mask)
        log(f"\n[안정성 점검] 시드 0~19로 재학습 (선정 결과: 시드 {args.seed}, n_init=10, Inertia {km.inertia_:,.2f})")
        for n_init, (aris, inertias, risk_same) in stab.items():
            log(f"  n_init={n_init:<2d} | 같은 해(ARI ≥ 0.9) {int((aris >= 0.9).sum())}/{len(aris)} | "
                f"ARI {aris.min():.2f}~{aris.max():.2f} | Inertia {inertias.min():,.2f}~{inertias.max():,.2f} | "
                f"위험군 = '연체 2회 이상' 고객과 동일 {int(risk_same.sum())}/{len(risk_same)}")
        log(f"  선정 결과의 위험군이 '6개월 연체 2회 이상' 고객과 정확히 같은가: "
            f"{np.array_equal(df['persona'].eq('연체 경험 위험군').to_numpy(), overdue_mask)}")

    # ---- 4. 군집 요약 ----
    summary = (df.groupby("cluster")[FEATURES + TARGETS].mean()
               .assign(n=df["cluster"].value_counts().sort_index(), persona=pd.Series(names)))
    summary["share"] = summary["n"] / len(df)
    order = summary.sort_values("is_overdue").index  # 연체율 낮은 순으로 정렬
    summary = summary.loc[order]
    summary.round(3).to_csv("reports/cluster_summary.csv", encoding="utf-8-sig")
    plot_profile(summary, df)

    log("\n[군집 요약] (실제 연체율 낮은 순)")
    for c, row in summary.iterrows():
        log(f"  군집 {c} · {row['persona']} | {int(row['n']):,}명 ({row['share']*100:.1f}%)")
        log(f"     나이 {row['age']:.1f} | 소득 {row['annual_income']:,.0f}만원 | 소비 {row['spending_score']:.1f} | "
            f"부채비율 {row['debt_ratio']:.2f} | 카드 {row['credit_card_count']:.2f}장 | "
            f"연체 {row['overdue_count_6m']:.2f}회")
        log(f"     (사후 검증) 신용점수 {row['credit_score']:.0f}점 | 실제 연체율 {row['is_overdue']*100:.1f}%")

    # ---- 5. 대표 고객: 각 군집 중심에 가장 가까운 고객 ----
    dist = np.linalg.norm(X - km.cluster_centers_[labels], axis=1)
    df["dist_to_center"] = dist
    rep_ids = df.groupby("cluster")["dist_to_center"].idxmin().loc[order]  # 군집 → 고객 행 번호
    reps = df.loc[rep_ids.values].copy()
    reps.insert(0, "customer_id", rep_ids.values)
    reps.round(3).to_csv("reports/cluster_representatives.csv", index=False, encoding="utf-8-sig")
    log("\n[군집별 대표 고객] (스케일링 공간에서 군집 중심과 가장 가까운 고객)")
    for _, r in reps.iterrows():
        log(f"  고객 #{int(r['customer_id'])} · {r['persona']} | 나이 {int(r['age'])} | 소득 {r['annual_income']:,.0f} | "
            f"부채비율 {r['debt_ratio']:.2f} | 연체 {int(r['overdue_count_6m'])}회 | 실제 연체 {int(r['is_overdue'])}")

    df[["cluster", "persona"]].rename_axis("customer_id").to_csv(
        "reports/cluster_labels.csv", encoding="utf-8-sig")

    with open("reports/clustering_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n저장 완료: figures/elbow_silhouette.png, figures/pca_clusters.png, figures/cluster_profile.png, "
          "reports/clustering_log.txt, reports/cluster_summary.csv, reports/cluster_labels.csv, "
          "reports/cluster_representatives.csv")


if __name__ == "__main__":
    main()
