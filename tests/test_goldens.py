"""The golden sets. The README compares component and pipeline scores, which
only means something if both levels are run on the same queries."""

import re

import pytest

from evals.common import PROJECT_ROOT, load_goldens

DATA_DIR = PROJECT_ROOT / "data" / "processed"
RETRIEVER = load_goldens("retriever_goldens")
GENERATOR = load_goldens("faithfulness_goldens")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_both_golden_sets_have_the_same_queries_in_the_same_order():
    assert len(RETRIEVER) == len(GENERATOR) == 20
    for retriever, generator in zip(RETRIEVER, GENERATOR):
        assert retriever["id"] == generator["id"]
        assert retriever["query"] == generator["query"]
        assert retriever["sources"] == generator["sources"]


def test_golden_ids_are_unique():
    assert len({golden["id"] for golden in RETRIEVER}) == len(RETRIEVER)


def test_every_golden_has_an_ideal_answer_and_context():
    for golden in RETRIEVER:
        assert golden["ideal_answer"].strip(), golden["id"]
    for golden in GENERATOR:
        assert golden["ideal_context"], golden["id"]


def test_every_source_is_a_processed_document():
    for golden in RETRIEVER:
        for source in golden["sources"]:
            assert (DATA_DIR / f"{source}.md").is_file(), (golden["id"], source)


@pytest.mark.parametrize("golden", GENERATOR, ids=lambda g: g["id"])
def test_ideal_context_is_quoted_from_its_source_document(golden):
    """The generator evals hand this context over as ground truth, so it must be
    the policy's own wording, labelled the way the retriever labels chunks."""
    for context in golden["ideal_context"]:
        label, body = context.split("\n", 1)
        source = label.removeprefix("[").removesuffix("]")
        assert source in golden["sources"]
        document = normalize((DATA_DIR / f"{source}.md").read_text(encoding="utf-8"))
        assert normalize(body) in document
