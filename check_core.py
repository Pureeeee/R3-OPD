"""Deterministic CPU unit checks for R3-OPD training core and 10-benchmark avg@8 evaluation."""
import math
import torch
from core import objective as o
from core.selection import transfer, select
from core.batching import local_slots, slot_weight
from eval import parsers as ep
from eval import protocol as proto


def check_training_core():
    torch.manual_seed(42)
    z = torch.randn(3, o.VOCAB_SIZE, dtype=torch.float64, requires_grad=True)

    # 1. Verify (K+2)-event probability conservation and analytical gradients for K in {0, 1, 2, 4}
    for k_alt in (0, 1, 2, 4):
        m = k_alt + 1
        ids = torch.arange(1, 1 + 3 * m, dtype=torch.long).reshape(3, m)
        logp = o.event_logp(z, ids)
        assert logp.shape == (3, m + 1)
        full = z.softmax(-1)
        explicit = full.gather(1, ids)
        expected = torch.cat([explicit, 1.0 - explicit.sum(-1, keepdim=True)], -1)
        assert torch.allclose(logp.exp(), expected, atol=1e-12, rtol=1e-10)
        assert torch.allclose(logp.exp().sum(-1), torch.ones(3, dtype=z.dtype), atol=1e-12)

        # Verify Proposition 1 analytical gradient on singleton events and residual bucket
        q = torch.randn(3, m + 1, dtype=torch.float64).softmax(-1)
        kl = (q * (q.log() - logp)).sum()
        grad_z = torch.autograd.grad(kl, z, retain_graph=True)[0]
        expected_singleton_grad = explicit - q[:, :m]
        assert torch.allclose(grad_z.gather(1, ids), expected_singleton_grad, atol=1e-10, rtol=1e-8)

        # Check record_loss masking and gradient support for every K
        response = ids[:, 0]
        qlog = o.event_logp(torch.randn_like(z), ids).detach()
        target = {
            "mask": [True, False, True],
            "positions": [0, 2],
            "event_ids": ids[[0, 2]].tolist(),
            "event_logq": qlog[[0, 2]].tolist(),
        }
        c0 = torch.tensor([-3.0, -2.0, -4.0])
        total, ordinary, visual, _, _ = o.record_loss(z, response, c0, target)
        assert torch.isfinite(total) and torch.allclose(total, ordinary + visual)
        g_ord = torch.autograd.grad(ordinary, z, retain_graph=True)[0]
        g_vis = torch.autograd.grad(visual, z, retain_graph=True)[0]
        assert torch.count_nonzero(g_ord[[0, 2]]) == 0 and torch.count_nonzero(g_vis[1]) == 0
        assert torch.count_nonzero(g_ord[1]) > 0 and torch.count_nonzero(g_vis[[0, 2]]) > 0

    # 2. Verify full-distribution TV distance and tie-breaking
    first = torch.randn(5, 17, dtype=torch.float64)
    second = torch.randn_like(first)
    assert torch.allclose(transfer(first, second), 0.5 * (first.softmax(-1) - second.softmax(-1)).abs().sum(-1))
    assert select([0.1, 0.3, 0.3, 0.2], [1, 2, 3, 4], [1, 2, 3, 4], 2) == [1, 2]

    # 3. Verify distributed sharding across 1, 2, 4, 8 GPUs and real-token normalization
    for world in (1, 2, 4, 8):
        for batch in (list(range(16)), list(range(5))):
            slots = [local_slots(batch, r, world=world) for r in range(world)]
            assert len({len(s) for s in slots}) == 1
            assert [i for s in slots for i in s if i is not None] == batch
            assert slot_weight(False, world, 100) == 0 and slot_weight(True, world, 100) == world / 100


def check_avg8_evaluation():
    # 1. Verify 10-benchmark suite totals (15,346 questions x 8 seeds = 122,768 responses)
    assert len(proto.ALL_BENCHMARKS) == 10
    assert len(proto.MATH_BENCHMARKS) == 5 and len(proto.VISUAL_BENCHMARKS) == 5
    assert "mathvision" not in proto.BENCHMARK_SPECS
    assert proto.TOTAL_QUESTIONS == 15346
    assert proto.DEFAULT_REPLICATES == 8
    assert len(proto.REPLICATE_SEED_BASES) == 8
    assert proto.TOTAL_AVG8_RESPONSES == 122768
    assert proto.resolve_benchmarks("all") == proto.ALL_BENCHMARKS
    assert proto.resolve_benchmarks("math") == proto.MATH_BENCHMARKS
    assert proto.resolve_benchmarks("visual") == proto.VISUAL_BENCHMARKS
    assert proto.resolve_benchmarks("sensitivity") == proto.SENSITIVITY_BENCHMARKS

    # 2. Verify all 8 replicate seeds per question are distinct and deterministic
    for bench in proto.ALL_BENCHMARKS:
        s1 = proto.replicate_seeds(bench, "sample_001")
        s2 = proto.replicate_seeds(bench, "sample_001")
        assert s1 == s2 and len(set(s1)) == 8

    # 3. Verify Geometry3K, OCRBench, and choice parsers
    assert ep.parse_geometry("Reasoning...\nFinal Answer: C") == "C"
    assert ep.parse_geometry_strict("Final Answer: (B).") == "B"
    assert ep.parse_geometry("Final Answer: A\nFinal Answer: B") is None
    assert ep.parse_choice_letter("Thus the correct answer is \\boxed{D}.") == "D"
    assert ep.score_ocrbench_item("The sign reads OPEN NOW.", ["open now"]) is True

    # 4. Verify HallusionBench official fAcc exclusion of figureless VS items and avg@8 order
    vs_no_fig_check = ep.compute_hallusion_metrics([
        {"correct": True, "category": "VD", "subcategory": "illusion", "set_id": "1", "figure_id": "1", "orig_question_id": "1"},
        {"correct": False, "category": "VS", "subcategory": "math", "set_id": "2", "figure_id": "0", "orig_question_id": "1"},
    ])
    assert math.isclose(vs_no_fig_check["aAcc"], 50.0)
    assert math.isclose(vs_no_fig_check["fAcc"], 100.0), "Figureless VS (figure_id=0) must be excluded from fAcc"
    assert math.isclose(vs_no_fig_check["qAcc"], 50.0)

    hall_reps = []
    for r in range(8):
        rows = [
            {"correct": True, "category": "VD", "subcategory": "s", "set_id": "1", "figure_id": "1", "question_pair_id": "q1"},
            {"correct": (r % 2 == 0), "category": "VD", "subcategory": "s", "set_id": "1", "figure_id": "1", "question_pair_id": "q1"},
            {"correct": True, "category": "VD", "subcategory": "s", "set_id": "2", "figure_id": "2", "question_pair_id": "q2"},
            {"correct": True, "category": "VD", "subcategory": "s", "set_id": "2", "figure_id": "2", "question_pair_id": "q2"},
        ]
        m = ep.compute_hallusion_metrics(rows)
        assert math.isclose(m["mean_percent"], (m["aAcc"] + m["fAcc"] + m["qAcc"]) / 3.0)
        hall_reps.append({"metrics": m})
    hall_avg8 = ep.aggregate_replicates(hall_reps, "hallusionbench", expected_replicates=8)
    assert hall_avg8["replicates"] == 8
    assert math.isclose(hall_avg8["primary_avg"], sum(x["metrics"]["mean_percent"] for x in hall_reps) / 8.0)

    # 5. Verify official WeMath four-dimensional half-credit (InadequateGeneralization = 0.5) & 1step filtering
    ig_half_check = ep.compute_wemath_metrics([
        {"correct": False, "ID": "10", "key": "1step_1"},       # excluded from 4D composite score
        {"correct": True, "ID": "1", "key": "2steps_1"},        # sub-question 1 correct
        {"correct": True, "ID": "1", "key": "2steps_2"},        # sub-question 2 correct
        {"correct": False, "ID": "1", "key": "2steps_multi"},   # composite wrong -> InadequateGeneralization (0.5)
    ])
    assert math.isclose(ig_half_check["score_strict_percent"], 50.0), "All sub-questions right + composite wrong must get 50% in Strict"
    assert math.isclose(ig_half_check["score_loose_percent"], 50.0), "All sub-questions right + composite wrong must get 50% in Loose"

    wm_reps = []
    for r in range(8):
        rows = [
            {"correct": True, "group_id": "g1", "is_subquestion": False},
            {"correct": True, "group_id": "g1", "is_subquestion": True},
            {"correct": (r < 4), "group_id": "g1", "is_subquestion": True},
        ]
        m = ep.compute_wemath_metrics(rows)
        assert math.isclose(m["mean_strict_loose_percent"], 0.5 * (m["score_strict_percent"] + m["score_loose_percent"]))
        wm_reps.append({"metrics": m})
    wm_avg8 = ep.aggregate_replicates(wm_reps, "wemath", expected_replicates=8)
    assert wm_avg8["replicates"] == 8 and math.isclose(wm_avg8["primary_avg"], 75.0)

    # 6. Verify unrounded group averages across all 10 benchmarks
    mock = {b: {"primary_avg": 50.04 if b in proto.MATH_BENCHMARKS else 60.04} for b in proto.ALL_BENCHMARKS}
    summary = ep.summarize_ten_benchmarks(mock)
    assert math.isclose(summary["groups"]["math_avg5"]["unrounded"], 50.04)
    assert math.isclose(summary["groups"]["visual_avg5"]["unrounded"], 60.04)
    assert math.isclose(summary["groups"]["overall_avg10"]["unrounded"], 55.04)


def main():
    check_training_core()
    check_avg8_evaluation()
    print("PASS: (K+2)-event conservation & gradients (K=0,1,2,4), TV, tie breaking, real-token normalization, and 10-benchmark avg@8 evaluation protocol")


if __name__ == "__main__":
    main()
