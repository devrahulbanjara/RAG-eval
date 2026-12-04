"""What each eval hands to DeepEval. The retriever, generator and judge are
faked, so these check the wiring of the evals, not the scores."""

from types import SimpleNamespace

import pytest

from evals import (
    answer_relevancy_eval,
    common,
    contextual_precision_eval,
    contextual_recall_eval,
    correctness_completeness_eval,
    faithfulness_eval,
    pipeline_eval,
)
from evals.run_log import PIPELINE_RUN_LOG_DIR, RUN_LOG_DIR

GOLDENS = {
    "retriever_goldens": [
        {"id": "g1", "query": "q1", "ideal_answer": "ideal answer 1", "sources": []}
    ],
    "faithfulness_goldens": [
        {"id": "g1", "query": "q1", "ideal_context": ["[a]\ngolden"], "sources": []}
    ],
}
RETRIEVED = ["[b]\nretrieved"]


def fake_retriever(query):
    return RETRIEVED


def fake_generator(query, context):
    return f"answer from {context}"


def no_retriever(query):
    raise AssertionError("a generator eval must not call the retriever")


@pytest.fixture
def captured(monkeypatch):
    """Run an eval's main() and capture what it passes to run_eval."""
    calls = {}

    def fake_run_eval(test_cases, metrics, run_log_dir=RUN_LOG_DIR):
        calls.update(test_cases=test_cases, metrics=metrics, run_log_dir=run_log_dir)

    def run(module, retriever=fake_retriever):
        monkeypatch.setattr(module, "load_goldens", GOLDENS.__getitem__)
        monkeypatch.setattr(module, "run_eval", fake_run_eval)
        if hasattr(module, "retrieve_context"):
            monkeypatch.setattr(module, "retrieve_context", retriever)
        if hasattr(module, "generate_response_from_context"):
            monkeypatch.setattr(
                module, "generate_response_from_context", fake_generator
            )
        module.main()
        return SimpleNamespace(**calls)

    return run


def metric_names(metrics):
    return sorted(type(metric).__name__ for metric in metrics)


@pytest.mark.parametrize("module", [contextual_precision_eval, contextual_recall_eval])
def test_retriever_evals_score_the_real_retrieval_against_the_ideal_answer(
    captured, module
):
    run = captured(module)
    (case,) = run.test_cases
    assert case.retrieval_context == RETRIEVED
    assert case.expected_output == "ideal answer 1"
    assert run.run_log_dir == RUN_LOG_DIR


def test_faithfulness_eval_uses_the_golden_context_not_the_retriever(captured):
    run = captured(faithfulness_eval, retriever=no_retriever)
    (case,) = run.test_cases
    assert case.retrieval_context == ["[a]\ngolden"]
    assert case.actual_output == "answer from ['[a]\\ngolden']"
    assert metric_names(run.metrics) == ["FaithfulnessMetric"]


def test_answer_relevancy_eval_uses_the_golden_context_not_the_retriever(captured):
    run = captured(answer_relevancy_eval, retriever=no_retriever)
    (case,) = run.test_cases
    assert case.actual_output == "answer from ['[a]\\ngolden']"
    assert metric_names(run.metrics) == ["AnswerRelevancyMetric"]


def test_pipeline_eval_generates_from_the_retrieved_context(captured):
    run = captured(pipeline_eval)
    (case,) = run.test_cases
    assert case.retrieval_context == RETRIEVED
    assert case.actual_output == f"answer from {RETRIEVED}"
    assert metric_names(run.metrics) == [
        "AnswerRelevancyMetric",
        "ContextualRelevancyMetric",
        "FaithfulnessMetric",
    ]
    assert run.run_log_dir == PIPELINE_RUN_LOG_DIR


def test_correctness_completeness_eval_compares_with_the_ideal_answer(captured):
    run = captured(correctness_completeness_eval)
    (case,) = run.test_cases
    assert case.actual_output == f"answer from {RETRIEVED}"
    assert case.expected_output == "ideal answer 1"
    assert [metric.name for metric in run.metrics] == ["Correctness", "Completeness"]
    assert run.run_log_dir == PIPELINE_RUN_LOG_DIR


@pytest.mark.parametrize(
    "module",
    [
        contextual_precision_eval,
        contextual_recall_eval,
        faithfulness_eval,
        answer_relevancy_eval,
        pipeline_eval,
        correctness_completeness_eval,
    ],
)
def test_every_metric_uses_the_shared_threshold_and_judge(captured, module):
    run = captured(module)
    for metric in run.metrics:
        assert metric.threshold == common.THRESHOLD
        assert metric.model is common.judge_model()


def test_judge_is_deterministic():
    judge = common.judge_model()
    assert judge.name == common.JUDGE_MODEL
    assert judge.temperature == 0


def test_run_eval_logs_the_result_and_warns_on_a_partial_run(
    monkeypatch, tmp_path, capsys
):
    sentinel = object()
    monkeypatch.setattr(common, "evaluate", lambda **kwargs: sentinel)
    logged = []

    def fake_log_run(result, run_log_dir):
        logged.append((result, run_log_dir))
        return [
            {
                "metric": "Faithfulness",
                "total": 20,
                "scored": 18,
                "errored": 2,
                "passed": 13,
                "errored_queries": [{"query": "q", "error": "timeout"}],
            }
        ]

    monkeypatch.setattr(common, "log_run", fake_log_run)
    common.run_eval([], [], tmp_path)

    assert logged == [(sentinel, tmp_path)]
    out = capsys.readouterr().out
    assert "Faithfulness: 13/18 passed, 2 errored" in out
    assert "2 of 20 queries were not scored" in out


def test_run_eval_does_not_stop_on_judge_errors(monkeypatch, tmp_path):
    seen = {}

    def fake_evaluate(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(test_results=[])

    monkeypatch.setattr(common, "evaluate", fake_evaluate)
    common.run_eval([], [], tmp_path)
    assert seen["error_config"].ignore_errors is True
    assert seen["cache_config"].write_cache is False
