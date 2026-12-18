"""
bonus_clustering_compare.py
===========================
보너스 2: K-Means 결과를 계층적 군집화(Agglomerative, Ward)와 DBSCAN과 비교합니다.
analysis_clustering.py와 같은 입력 변수 6개, 같은 StandardScaler를 사용합니다.

계층적 군집화와 DBSCAN은 메모리·시간 비용이 커서, 시드를 고정한 3,000건 샘플로 비교합니다.
비교 지표:
    - Silhouette Score (군집 분리도)
    - ARI (Adjusted Rand Index): K-Means 라벨과 얼마나 일치하는지 (1 = 완전 일치, 0 = 무작위 수준)
    - 군집별 실제 연체율의 차이 (비즈니스적으로 위험군을 분리해 내는지)

생성 파일:
    figures/bonus_clustering_compare.png, reports/bonus_clustering_log.txt

사용법:
    python bonus_clustering_compare.py
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from model_utils import FEATURES, load_data
from plot_style import use_korean_font

N_SAMPLE = 3000
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def fmt_sil(sil):
    return "계산 불가(군집 1개)" if np.isnan(sil) else f"{sil:.4f}"


def summarize(name, labels, X, y, km_labels):
    """알고리즘 하나의 결과를 기록하고 (이름, 라벨)을 돌려줍니다."""
    mask = labels != -1  # DBSCAN의 노이즈(-1)는 실루엣 계산에서 제외
    n_clusters = len(set(labels[mask]))
    sil = silhouette_score(X[mask], labels[mask]) if n_clusters > 1 else float("nan")
    ari = adjusted_rand_score(km_labels, labels)
    rates = pd.Series(y).groupby(labels).agg(["mean", "size"])
    log(f"\n[{name}] 군집 {n_clusters}개 | 노이즈 {int((~mask).sum())}건 | "
        f"Silhouette {fmt_sil(sil)} | K-Means와의 ARI {ari:.3f}")
    for c, row in rates.iterrows():
        tag = "노이즈" if c == -1 else f"군집 {c}"
        log(f"    {tag:<6s} {int(row['size']):>5,}명 | 실제 연체율 {row['mean']*100:5.1f}%")
    return sil, ari, rates["mean"].max() - rates["mean"].min()


def main():
    parser = argparse.ArgumentParser(description="군집화 알고리즘 비교 (보너스)")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    args = parser.parse_args()

    use_korean_font()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = load_data()
    scaler = StandardScaler().fit(df[FEATURES])
    sample = df.sample(N_SAMPLE, random_state=args.seed)
    X = scaler.transform(sample[FEATURES])
    y = sample["is_overdue"].to_numpy()
    log(f"비교 샘플: {N_SAMPLE:,}건 (시드 {args.seed}), 입력 변수 {len(FEATURES)}개, StandardScaler")

    # 1) K-Means: 전체 데이터로 학습한 모델을 샘플에 적용 (analysis_clustering.py와 동일 조건)
    km = KMeans(n_clusters=4, n_init=10, random_state=args.seed).fit(scaler.transform(df[FEATURES]))
    km_labels = km.predict(X)

    # 2) 계층적 군집화 (Ward): K-Means와 같은 K=4
    agg_labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X)

    # 3) DBSCAN: min_samples = 2 × 차원 수, eps는 k-거리 그래프의 90번째 백분위수로 설정
    min_samples = 2 * len(FEATURES)
    k_dist = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1])
    eps = float(np.percentile(k_dist, 90))
    db_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    log(f"DBSCAN 파라미터: min_samples={min_samples}, eps={eps:.3f} (k-거리 90번째 백분위수)")

    results = {}
    for name, labels in (("K-Means (K=4)", km_labels), ("계층적 군집화 Ward (K=4)", agg_labels),
                         ("DBSCAN", db_labels)):
        results[name] = summarize(name, labels, X, y, km_labels)

    log("\n[요약] 알고리즘 | Silhouette | K-Means와의 ARI | 군집 간 연체율 최대 차이")
    for name, (sil, ari, gap) in results.items():
        log(f"  {name:<22s} | {fmt_sil(sil)} | {ari:.3f} | {gap*100:.1f}%p")

    # PCA 2차원 비교 그림
    Z = PCA(n_components=2, random_state=args.seed).fit_transform(X)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, (name, labels) in zip(axes, (("K-Means (K=4)", km_labels),
                                         ("계층적 군집화 Ward (K=4)", agg_labels),
                                         ("DBSCAN", db_labels))):
        for c in sorted(set(labels)):
            m = labels == c
            ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.5,
                       color="lightgray" if c == -1 else None,
                       label="노이즈" if c == -1 else f"군집 {c}")
        sil, ari, gap = results[name]
        ax.set_title(f"{name}\nSilhouette {fmt_sil(sil)} · ARI {ari:.2f} · 연체율 차이 {gap*100:.0f}%p")
        ax.set_xlabel("PC1")
        ax.legend(markerscale=3, fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PC2")
    fig.suptitle(f"군집화 알고리즘 비교 (표본 {N_SAMPLE:,}건, PCA 2차원)")
    fig.tight_layout()
    fig.savefig("figures/bonus_clustering_compare.png", dpi=150)
    plt.close(fig)

    with open("reports/bonus_clustering_log.txt", "w", encoding="utf-8") as fp:
        fp.write("\n".join(LOG) + "\n")
    print("\n저장 완료: figures/bonus_clustering_compare.png, reports/bonus_clustering_log.txt")


if __name__ == "__main__":
    main()
