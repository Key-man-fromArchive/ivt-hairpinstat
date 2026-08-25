"""학습 범위 게이트 회귀 테스트.

dna24 계수는 Tm 25-55 C 구간에서 적합되었다 (Array Melt 측정 20-60 C, 공개
데이터셋이 Tm 25-55 변이만 유지, Nat Commun 16:5572, 2025). 그 범위 밖 예측은
검증된 적이 없는 외삽이므로 호출자가 구분할 수 있어야 한다.
"""

import pytest
from ivt_hairpinstat.core.predictor import HairpinPredictor, SaltConditions


@pytest.fixture(scope="module")
def linear():
    return HairpinPredictor(use_gnn=False)


@pytest.fixture(scope="module")
def auto():
    p = HairpinPredictor(auto_select_model=True)
    if not p._gnn_available:
        pytest.skip("GNN unavailable")
    return p


def _gc_hairpin(stem_bp: int):
    stem = "GC" * (stem_bp // 2) + ("G" if stem_bp % 2 else "")
    comp = "".join({"G": "C", "C": "G", "A": "T", "T": "A"}[b] for b in reversed(stem))
    return stem + "TTTT" + comp, "(" * stem_bp + "...." + ")" * stem_bp


class TestDomainGate:
    def test_out_of_domain_is_reported(self, linear):
        """범위 밖이면 사유를 밝히고 신뢰도를 낮춘다."""
        seq, struct = _gc_hairpin(12)
        r = linear.predict(sequence=seq, structure=struct)
        assert r.Tm > linear.TM_TRAINING_MAX_C
        assert r.warning and "outside" in r.warning
        assert r.confidence == "low"

    def test_in_domain_carries_no_caveat(self, linear):
        """범위 안이면 경고 없이 보고한다 -- 게이트가 과하게 걸리면 안 된다."""
        seq, struct = "ATATTTTTATAT", "((((....))))"
        r = linear.predict(sequence=seq, structure=struct)
        assert linear.TM_TRAINING_MIN_C <= r.Tm <= linear.TM_TRAINING_MAX_C
        assert r.warning is None

    def test_gate_applies_to_the_gnn_too(self, auto):
        """GNN도 같은 창에서 학습됐으므로 예외가 아니다.

        이전에는 GNN 경로가 confidence="high"를 무조건 반환해, 14 C 오차와
        검증된 예측을 구분할 수 없었다.
        """
        gnn_only = HairpinPredictor(use_gnn=True)
        seq, struct = _gc_hairpin(12)
        r = gnn_only.predict(sequence=seq, structure=struct)
        if r.Tm > gnn_only.TM_TRAINING_MAX_C:
            assert r.confidence == "low"
            assert r.warning

    def test_reported_value_is_gated_not_just_the_reference(self, auto):
        """보고되는 값(염 보정 후)도 창을 통과해야 한다.

        게이트가 1 M 기준 Tm만 검사하고 호출자는 Tm_adjusted를 쓰면, 실제로
        노출되는 숫자는 아무도 검사하지 않는다. 스템 2 bp 헤어핀이 84.9 C로
        나오면서 confidence="high", 경고 없음이었다 -- 기준값 46.75가 창 안이라서.
        """
        seq, struct = "ACGGTCATCGAGTTCAAGGA", ".((.....)).........."
        r = auto.predict(
            sequence=seq,
            structure=struct,
            salt_conditions=SaltConditions(Na=0.05, Mg=0.003, K=0.0),
        )
        reported = r.Tm_adjusted if r.Tm_adjusted is not None else r.Tm
        assert reported < 60.0, f"보정 후 Tm이 비현실적: {reported}"
        if not (auto.TM_TRAINING_MIN_C <= reported <= auto.TM_TRAINING_MAX_C):
            assert r.confidence == "low"
            assert r.warning


class TestCrossCheckGuard:
    def test_simple_hairpin_class_is_guarded(self, linear):
        """루프 5-6 nt 헤어핀도 direct Tm 파탄으로부터 보호된다.

        가드 조건을 `structure_type in coef_Tm_by_type`로 잡으면, 분류기는
        "simple_hairpin"을 계수 파일은 "simple"을 쓰기 때문에 이 클래스 전체가
        무방비가 된다. 16 bp 스템이 152 C로 나왔고 열역학 경로는 88.7 C였다.
        """
        seq = "CTAGTCGACGTGGTCCTTTTTGGACCACGTCGACTAG"
        struct = "((((((((((((((((.....))))))))))))))))"
        assert linear._classify_structure(struct) == "simple_hairpin"
        assert "simple_hairpin" in linear._TM_CROSSCHECK_TYPES

        r = linear.predict(sequence=seq, structure=struct)
        assert r.Tm < 100.0, f"여전히 외삽 중: {r.Tm}"
        assert "thermo_corrected" in r.prediction_method

    def test_agreeing_routes_are_not_substituted(self, linear):
        """두 경로가 일치하면 값을 갈아치우지 않는다."""
        seq, struct = _gc_hairpin(4)
        r = linear.predict(sequence=seq, structure=struct)
        assert "thermo_corrected" not in r.prediction_method


class TestGnnSaturation:
    def test_threshold_has_headroom_above_training_max(self, linear):
        """임계값은 학습 상한 + 범위 내 오차만큼 여유가 있어야 한다.

        상한 55를 그대로 쓰면 경계 근처의 진짜 범위 내 서열을 GNN에서 빼앗아
        범위 내 MAE가 5.27 -> 6.05로 나빠졌다.
        """
        assert linear.GNN_SATURATION_CEILING_C > linear.TM_TRAINING_MAX_C
        assert not linear._gnn_is_saturated(linear.TM_TRAINING_MAX_C)

    def test_explicit_gnn_request_is_honoured(self):
        """use_gnn=True는 명시적 요청이므로 걸러내지 않는다.

        벤치마크가 순수 GNN 출력에 의존한다. auto 모드에만 폴백을 적용한다.
        """
        p = HairpinPredictor(use_gnn=True)
        if not p._gnn_available:
            pytest.skip("GNN unavailable")
        seq, struct = _gc_hairpin(12)
        r = p.predict(sequence=seq, structure=struct)
        assert r.prediction_method == "gnn"
