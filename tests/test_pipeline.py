"""
tests/test_pipeline.py
======================
분석 파이프라인의 핵심 약속을 확인하는 단위 테스트입니다.

    1) 데이터: data_gen.py가 커밋된 finance_data.csv와 바이트 단위로 같은 파일을 만든다 (시드 재현성)
    2) 페르소나 이름 규칙: 군집 중심의 특징으로 이름을 붙이며, 군집 번호 순서에 영향받지 않는다
    3) 군집 결과: 연체 경험 위험군 = "6개월 연체 2회 이상" 고객, 커밋된 군집 라벨과 일치
    4) 모델·SHAP: credit_score 미사용, 기준값 + SHAP 합 = 예측 확률 (가법성), 대표 고객 판정
    5) 드리프트: 같은 분포의 PSI ≈ 0, 이동한 분포의 PSI는 크게
    6) 고객 안내 문구: 개별 SHAP 값의 사유를 따른다 (연체 0회·소득 1,500만원 → 소득이 사유)

사용법 (저장소 최상위 폴더에서):
    python -m unittest discover tests -v
"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # 스크립트들이 상대 경로(finance_data.csv, reports/)를 사용하므로

from analysis_clustering import name_personas  # noqa: E402
from drift_monitor import psi  # noqa: E402
from model_utils import FEATURES, REJECT_THRESHOLD, customer_message, load_data, train_model  # noqa: E402


class TestData(unittest.TestCase):
    def test_data_gen_reproduces_committed_csv(self):
        """data_gen.py를 빈 폴더에서 실행하면 커밋된 finance_data.csv와 바이트 단위로 같아야 한다."""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.join(ROOT, "data_gen.py")], cwd=tmp,
                           check=True, capture_output=True)
            with open(os.path.join(tmp, "finance_data.csv"), "rb") as f:
                generated = f.read()
        with open(os.path.join(ROOT, "finance_data.csv"), "rb") as f:
            committed = f.read()
        self.assertEqual(generated, committed)

    def test_dataset_shape_and_imbalance(self):
        df = load_data()
        self.assertEqual(df.shape, (10000, 8))
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertAlmostEqual(df["is_overdue"].mean(), 0.1201, places=4)


class TestPersonaNaming(unittest.TestCase):
    CENTERS = pd.DataFrame(
        [[58, 4800, 49, 0.68, 4.9, 0.34],   # 나이 많고 고부채
         [31, 5200, 45, 0.68, 5.0, 0.34],   # 젊고 고부채
         [45, 5060, 54, 0.20, 5.1, 0.31],   # 저부채
         [45, 5030, 51, 0.49, 4.9, 2.17]],  # 연체 많음
        columns=FEATURES)

    def test_rule_assigns_expected_names(self):
        names = name_personas(self.CENTERS)
        self.assertEqual(names, {0: "고부채 장년층", 1: "고부채 청년층",
                                 2: "저부채 우량군", 3: "연체 경험 위험군"})

    def test_names_follow_features_not_cluster_order(self):
        """군집 번호 순서를 바꿔도 같은 중심에는 같은 이름이 붙어야 한다."""
        shuffled = self.CENTERS.iloc[[3, 0, 2, 1]].reset_index(drop=True)
        names = name_personas(shuffled)
        self.assertEqual(names, {0: "연체 경험 위험군", 1: "고부채 장년층",
                                 2: "저부채 우량군", 3: "고부채 청년층"})

    def test_other_k_uses_generic_names(self):
        names = name_personas(self.CENTERS.iloc[:3])
        self.assertEqual(names, {0: "군집 0", 1: "군집 1", 2: "군집 2"})


class TestClustering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.scaler = StandardScaler().fit(cls.df[FEATURES])
        cls.X = cls.scaler.transform(cls.df[FEATURES])
        cls.km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(cls.X)
        centers = pd.DataFrame(cls.scaler.inverse_transform(cls.km.cluster_centers_), columns=FEATURES)
        cls.persona = pd.Series(cls.km.labels_).map(name_personas(centers))

    def test_matches_committed_cluster_labels(self):
        committed = pd.read_csv("reports/cluster_labels.csv", index_col="customer_id")
        self.assertTrue((committed["persona"].to_numpy() == self.persona.to_numpy()).all())

    def test_risk_group_is_exactly_two_or_more_overdues(self):
        risk = self.persona.eq("연체 경험 위험군").to_numpy()
        self.assertTrue(np.array_equal(risk, (self.df["overdue_count_6m"] >= 2).to_numpy()))
        self.assertEqual(int(risk.sum()), 963)

    def test_scaling_is_standardized(self):
        """K-Means 입력은 평균 0, 표준편차 1로 스케일링되어 있어야 한다 (소득이 거리를 지배하지 않도록)."""
        np.testing.assert_allclose(self.X.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(self.X.std(axis=0), 1, atol=1e-9)


class TestModelAndShap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.model, _, cls.X_test, _, _ = train_model(cls.df, seed=42)
        cls.explainer = shap.TreeExplainer(cls.model)

    def test_credit_score_not_used(self):
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)
        self.assertNotIn("credit_score", self.model.feature_names_in_)

    def test_shap_additivity(self):
        """기준값 + 변수별 SHAP 합 = 예측 확률 (TreeExplainer의 가법성)."""
        X = self.X_test.iloc[:300]
        ex = self.explainer(X)
        reconstructed = ex.base_values[:, 1] + ex.values[:, :, 1].sum(axis=1)
        prob = self.model.predict_proba(X)[:, 1]
        self.assertLess(np.abs(reconstructed - prob).max(), 1e-9)

    def test_representative_cases(self):
        """README의 승인/거절 사례: #861 거절(62.4%), #2822 승인(1.3%)."""
        prob = self.model.predict_proba(self.df.loc[[861, 2822], FEATURES])[:, 1]
        self.assertAlmostEqual(prob[0], 0.624, places=3)
        self.assertAlmostEqual(prob[1], 0.013, places=3)
        self.assertGreaterEqual(prob[0], REJECT_THRESHOLD)
        self.assertLess(prob[1], REJECT_THRESHOLD)

    def _message_for(self, values):
        x = pd.DataFrame([values], columns=FEATURES)
        prob = float(self.model.predict_proba(x)[0, 1])
        sv = self.explainer(x).values[0, :, 1]
        return prob, sv, customer_message(sv, x.iloc[0], prob >= REJECT_THRESHOLD)

    def test_message_low_income_blames_income_not_overdue(self):
        """평가에서 발견된 버그의 회귀 테스트: 연체 0회·소득 1,500만원 고객은 소득이 사유여야 한다."""
        prob, sv, msg = self._message_for([45, 1500, 50, 0.5, 5, 0])
        self.assertGreaterEqual(prob, REJECT_THRESHOLD)
        self.assertEqual(FEATURES[int(np.argmax(sv))], "annual_income")
        self.assertIn("연 소득 1,500만원", msg)
        self.assertNotIn("연체", msg.split("개선 방법")[0].replace("승인이 어렵습니다", ""))

    def test_message_overdue_case_blames_overdue(self):
        prob, _, msg = self._message_for([45, 5000, 50, 0.8, 5, 2])
        self.assertGreaterEqual(prob, REJECT_THRESHOLD)
        self.assertIn("최근 6개월 연체 2회", msg)
        self.assertIn("부채 비율 80%", msg)

    def test_message_approval_lists_strengths(self):
        prob, _, msg = self._message_for([45, 5000, 50, 0.5, 5, 0])
        self.assertLess(prob, REJECT_THRESHOLD)
        self.assertTrue(msg.startswith("승인 기준을 충족합니다"))
        self.assertIn("최근 연체 이력 없음", msg)


class TestPsi(unittest.TestCase):
    def test_identical_distribution_is_zero(self):
        x = np.random.default_rng(0).normal(5000, 2000, 5000)
        self.assertAlmostEqual(psi(x, x), 0.0, places=10)

    def test_shifted_distribution_is_large(self):
        x = np.random.default_rng(0).normal(5000, 2000, 5000)
        self.assertGreater(psi(x, x * 0.8), 0.25)

    def test_discrete_feature_uses_categories(self):
        a = np.array([0] * 60 + [1] * 30 + [2] * 10)
        b = np.array([0] * 30 + [1] * 30 + [2] * 40)
        expected = sum((q - p) * np.log(q / p) for p, q in [(0.6, 0.3), (0.3, 0.3), (0.1, 0.4)])
        self.assertAlmostEqual(psi(a, b), expected, places=10)


if __name__ == "__main__":
    unittest.main()
