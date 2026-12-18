"""
plot_style.py
=============
matplotlib에서 한글이 깨지지 않도록 운영체제에 맞는 한글 폰트를 설정합니다.

matplotlib의 기본 폰트(DejaVu Sans)에는 한글 글리프가 없어서 한글이 네모(□)로
표시됩니다. 아래 목록에서 시스템에 설치된 첫 번째 폰트를 사용합니다.
    macOS   : AppleGothic (기본 설치)
    Windows : Malgun Gothic (맑은 고딕, 기본 설치)
    Linux   : NanumGothic 또는 Noto Sans CJK KR
"""

import warnings

import matplotlib
from matplotlib import font_manager

KOREAN_FONTS = ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic",
                "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]


def use_korean_font():
    """설치된 한글 폰트를 찾아 matplotlib 기본 폰트로 지정하고, 폰트 이름을 반환합니다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in KOREAN_FONTS:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            # 한글 폰트는 유니코드 마이너스(−) 기호가 없는 경우가 많아 ASCII '-'를 사용
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn("한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다. "
                  "NanumGothic 등 한글 폰트를 설치해 주세요.")
    return None
