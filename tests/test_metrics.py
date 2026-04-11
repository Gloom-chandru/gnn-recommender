"""
Unit tests for ranking evaluation metrics.
"""

import pytest
from backend.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    average_precision_at_k,
    evaluate_ranking,
)


class TestPrecisionAtK:
    def test_perfect(self):
        assert precision_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k([4, 5, 6], {1, 2, 3}, 3) == 0.0

    def test_partial(self):
        assert precision_at_k([1, 4, 2], {1, 2, 3}, 3) == pytest.approx(2 / 3)

    def test_k_larger_than_list(self):
        assert precision_at_k([1], {1, 2, 3}, 3) == pytest.approx(1 / 3)

    def test_empty(self):
        assert precision_at_k([], {1, 2}, 5) == 0.0


class TestRecallAtK:
    def test_perfect(self):
        assert recall_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0

    def test_half(self):
        assert recall_at_k([1, 4], {1, 2}, 2) == 0.5

    def test_empty_relevant(self):
        assert recall_at_k([1, 2], set(), 2) == 0.0


class TestNDCGAtK:
    def test_perfect_single(self):
        assert ndcg_at_k([1], {1}, 1) == 1.0

    def test_zero_when_no_hits(self):
        assert ndcg_at_k([4, 5], {1, 2}, 2) == 0.0

    def test_order_matters(self):
        # Relevant at position 1 should score higher than position 2
        ndcg_first = ndcg_at_k([1, 4], {1}, 2)
        ndcg_second = ndcg_at_k([4, 1], {1}, 2)
        assert ndcg_first > ndcg_second


class TestHitRateAtK:
    def test_hit(self):
        assert hit_rate_at_k([4, 1, 5], {1, 2}, 3) == 1.0

    def test_miss(self):
        assert hit_rate_at_k([4, 5, 6], {1, 2}, 3) == 0.0


class TestMRR:
    def test_first_position(self):
        assert reciprocal_rank([1, 2, 3], {1}, 3) == 1.0

    def test_second_position(self):
        assert reciprocal_rank([4, 1, 3], {1}, 3) == 0.5

    def test_no_hit(self):
        assert reciprocal_rank([4, 5, 6], {1}, 3) == 0.0


class TestAveragePrecision:
    def test_all_relevant(self):
        assert average_precision_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0

    def test_none_relevant(self):
        assert average_precision_at_k([4, 5, 6], {1, 2, 3}, 3) == 0.0


class TestEvaluateRanking:
    def test_basic(self):
        preds = {1: [10, 20, 30], 2: [20, 10, 30]}
        truth = {1: {10, 30}, 2: {20}}
        results = evaluate_ranking(preds, truth, k_values=[3])
        assert len(results) == 1
        assert results[0].k == 3
        assert results[0].num_users == 2
        assert results[0].precision > 0

    def test_no_overlap(self):
        preds = {1: [10, 20]}
        truth = {2: {30}}
        results = evaluate_ranking(preds, truth, k_values=[2])
        assert results[0].num_users == 0
