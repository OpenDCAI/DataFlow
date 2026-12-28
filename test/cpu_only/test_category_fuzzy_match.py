import pytest

from dataflow.utils.reasoning.CategoryFuzz import CategoryUtils


pytestmark = pytest.mark.cpu

LABELS = [
    (primary, secondary)
    for primary, secondaries in CategoryUtils.secondary_categories.items()
    for secondary in secondaries
]


@pytest.mark.parametrize("change", [str, str.lower, str.upper, "3.1 {}".format])
def test_listed_categories_match_themselves(change):
    utils = CategoryUtils()

    for primary, secondary in LABELS:
        assert utils.normalize_categories(change(primary), change(secondary)) == {
            "primary_category": primary,
            "secondary_category": secondary,
        }


@pytest.mark.parametrize(
    "primary, raw, secondary",
    [
        (
            "Geometry and Topology",
            "Euclidean, Analytic and Convex Geometry",
            "Euclidean, Analytic, and Convex/Discrete Geometry",
        ),
        (
            "Algebra and Number Theory",
            "Ring Theory and Field Theory",
            "Ring Theory, Field Theory, and Polynomial Algebra",
        ),
        ("Arithmetic", "basic arithmetics", "Basic Arithmetic and Number Operations"),
    ],
)
def test_near_matches(primary, raw, secondary):
    result = CategoryUtils().normalize_categories(primary, raw)

    assert result["secondary_category"] == secondary


def test_unrelated_label_is_rejected():
    assert CategoryUtils().fuzzy_match_label("zzz", ["Number Theory"]) is None
