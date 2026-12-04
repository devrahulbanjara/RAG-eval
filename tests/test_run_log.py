"""log_run: how every query is classified and what gets written to the run log."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from evals import run_log


def metric(name="Faithfulness", score=None, success=None, error=None):
    return SimpleNamespace(
        name=name,
        score=score,
        success=success,
        error=error,
        threshold=0.7,
        evaluation_model="gpt-4o-mini",
    )


def case(query, *metrics_data):
    return SimpleNamespace(input=query, metrics_data=list(metrics_data))


def result(*test_results):
    return SimpleNamespace(test_results=list(test_results))


@pytest.fixture
def fixed_commit(monkeypatch):
    monkeypatch.setattr(run_log, "current_commit", lambda: "abc1234")


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_passed_failed_and_errored_are_counted_apart(tmp_path, fixed_commit):
    runs = run_log.log_run(
        result(
            case("q1", metric(score=0.9, success=True)),
            case("q2", metric(score=0.7, success=True)),
            case("q3", metric(score=0.2, success=False)),
            case("q4", metric(error="judge timed out")),
        ),
        tmp_path,
    )
    (run,) = runs
    assert run["total"] == 4
    assert run["scored"] == 3
    assert run["errored"] == 1
    assert run["passed"] == 2
    assert run["failed_queries"] == ["q3"]
    assert run["errored_queries"] == [{"query": "q4", "error": "judge timed out"}]


def test_errored_queries_are_left_out_of_pass_rate_and_average(tmp_path, fixed_commit):
    (run,) = run_log.log_run(
        result(
            case("q1", metric(score=1.0, success=True)),
            case("q2", metric(score=0.0, success=False)),
            case("q3", metric(error="rate limited")),
        ),
        tmp_path,
    )
    assert run["pass_rate"] == 0.5
    assert run["average_score"] == 0.5


def test_each_metric_is_logged_to_its_own_file(tmp_path, fixed_commit):
    run_log.log_run(
        result(
            case(
                "q1",
                metric("Contextual Relevancy", 0.4, False),
                metric("Answer Relevancy", 0.9, True),
            )
        ),
        tmp_path,
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "answer_relevancy.jsonl",
        "contextual_relevancy.jsonl",
    ]
    (logged,) = read_log(tmp_path / "contextual_relevancy.jsonl")
    assert logged["metric"] == "Contextual Relevancy"
    assert logged["commit"] == "abc1234"
    assert logged["threshold"] == 0.7
    assert logged["judge_model"] == "gpt-4o-mini"


def test_runs_are_appended_not_overwritten(tmp_path, fixed_commit):
    for _ in range(2):
        run_log.log_run(result(case("q1", metric(score=1.0, success=True))), tmp_path)
    assert len(read_log(tmp_path / "faithfulness.jsonl")) == 2


def test_run_with_no_scored_query_is_returned_but_not_written(tmp_path, fixed_commit):
    (run,) = run_log.log_run(
        result(case("q1", metric(error="quota")), case("q2", metric(error="quota"))),
        tmp_path,
    )
    assert run["scored"] == 0
    assert run["pass_rate"] is None
    assert run["average_score"] is None
    assert not (tmp_path / "faithfulness.jsonl").exists()


def test_long_errors_are_truncated(tmp_path, fixed_commit):
    (run,) = run_log.log_run(result(case("q1", metric(error="x" * 1000))), tmp_path)
    assert len(run["errored_queries"][0]["error"]) == run_log.MAX_ERROR_LENGTH


def git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "evals" / "results").mkdir(parents=True)
    (tmp_path / "evals" / "results" / "faithfulness.jsonl").write_text("{}\n")
    (tmp_path / "app.py").write_text("x = 1\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_clean_tree_is_not_dirty(repo):
    assert not run_log.current_commit(repo).endswith("-dirty")


def test_new_eval_results_do_not_make_the_tree_dirty(repo):
    with (repo / "evals" / "results" / "faithfulness.jsonl").open("a") as f:
        f.write("{}\n")
    (repo / "evals" / "results" / "pipeline").mkdir()
    (repo / "evals" / "results" / "pipeline" / "correctness.jsonl").write_text("{}\n")
    assert not run_log.current_commit(repo).endswith("-dirty")


def test_code_changes_make_the_tree_dirty(repo):
    (repo / "app.py").write_text("x = 2\n")
    assert run_log.current_commit(repo).endswith("-dirty")


def test_no_git_repo_gives_no_commit(tmp_path):
    assert run_log.current_commit(tmp_path) is None
