"""염 보정 회귀 테스트.

Owczarzy 2008의 길이 의존 항은 15-30 bp duplex로 적합되었다. 헤어핀 스템은
2-6 bp가 흔하므로 그 항을 그대로 적용하면 보정 전체의 부호가 뒤집힌다.
"""

import pytest
from ivt_hairpinstat.core.thermodynamics import (
    MIN_LENGTH_TERM_BP,
    get_mg_adjusted_tm,
    get_na_adjusted_tm,
    get_salt_adjusted_tm,
)

# 문제를 처음 드러낸 조건
BASE_TM = 46.75
GC = 50.0
PCR = {"Na": 0.05, "Mg": 0.003, "from_Na": 1.0}


@pytest.mark.parametrize("n_bp", [2, 3, 4, 5, 6, 7])
def test_short_stem_does_not_invert_the_correction(n_bp):
    """1 M -> 50 mM 으로 낮추는데 Tm이 오르면 안 된다.

    n_bp=2 에서 84.94 C가 나왔다 (+38.19). 부호가 n_bp=5 와 6 사이에서
    바뀌었으므로 짧은 스템 전체가 영향을 받았다.
    """
    adjusted = get_salt_adjusted_tm(BASE_TM, GC, n_bp=n_bp, **PCR)
    assert adjusted < BASE_TM, f"n_bp={n_bp}: {adjusted:.2f} >= {BASE_TM}"


def test_length_term_is_clamped_not_dropped():
    """적합 범위 밖에서는 경계값으로 고정하되 항을 없애지는 않는다.

    0으로 없애면 Mg 농도 의존성까지 함께 사라진다 -- 이 항이 Mg-only 식의
    농도 의존성 대부분을 담고 있다.
    """
    floor = get_salt_adjusted_tm(BASE_TM, GC, n_bp=MIN_LENGTH_TERM_BP, **PCR)
    for n in range(2, MIN_LENGTH_TERM_BP):
        assert get_salt_adjusted_tm(BASE_TM, GC, n_bp=n, **PCR) == pytest.approx(floor)
    # 적합 범위 안은 길이에 따라 달라져야 한다
    assert get_salt_adjusted_tm(BASE_TM, GC, n_bp=20, **PCR) != pytest.approx(floor)


@pytest.mark.parametrize("n_bp", [2, 4, 8, 20])
def test_magnesium_concentration_dependence_is_monotonic(n_bp):
    """Mg를 늘리면 Tm이 올라가야 한다 (Mg-only 조건)."""
    tms = [
        get_mg_adjusted_tm(69.96, 66.7, mg, 0.0, 1.0, None, n_bp)
        for mg in (0.001, 0.002, 0.005, 0.010, 0.020)
    ]
    assert tms == sorted(tms), f"n_bp={n_bp}: {tms}"


@pytest.mark.parametrize("na", [0.5, 0.25, 0.2, 0.115, 0.05])
def test_magnesium_never_destabilises(na):
    """Mg2+ 추가가 Na+ 단독보다 Tm을 낮출 수는 없다.

    Owczarzy 2008은 R = sqrt(Mg)/Na = 0.22 에서 식이 갈리고 두 분기가 만나지
    않는다. 250 mM -> 248 mM 에서 42.40 -> 35.43 으로 떨어졌고 방향도 반대였다.
    """
    na_only = get_na_adjusted_tm(BASE_TM, GC, na, 1.0)
    with_mg = get_salt_adjusted_tm(BASE_TM, GC, Na=na, Mg=0.003, from_Na=1.0, n_bp=2)
    assert with_mg >= na_only - 1e-6, f"Na={na}: {with_mg:.2f} < {na_only:.2f}"


def test_no_step_across_the_regime_boundary():
    """R = 0.22 경계를 지날 때 계단이 생기지 않아야 한다."""
    prev = None
    worst = 0.0
    for na in (0.40, 0.30, 0.26, 0.250, 0.248, 0.24, 0.20, 0.15, 0.115, 0.05):
        t = get_salt_adjusted_tm(BASE_TM, GC, Na=na, Mg=0.003, from_Na=1.0, n_bp=2)
        if prev is not None:
            worst = max(worst, abs(t - prev))
        prev = t
    assert worst < 3.0, f"인접 조건 사이 점프 {worst:.2f} C (수정 전 7.0)"


def test_long_stems_are_unchanged():
    """적합 범위 안(n_bp >= 8)의 값은 회귀가 없어야 한다."""
    # 수정 전에 측정한 값
    assert get_salt_adjusted_tm(BASE_TM, GC, n_bp=20, **PCR) == pytest.approx(39.72, abs=0.01)
    assert get_salt_adjusted_tm(BASE_TM, GC, n_bp=30, **PCR) == pytest.approx(38.97, abs=0.01)
