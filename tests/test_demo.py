import pytest

from review_nlp.cli import build_parser
from review_nlp.demo import (
    EMPTY_HTML,
    EXAMPLES,
    ISSUE_COLOR_MAP,
    NOT_GIVEN,
    VIEW_KEYS,
    analyze_view,
    highlight_spans,
    load_model,
    model_card_markdown,
    parse_stars,
)
from review_nlp.taxonomy import ISSUES

from .conftest import SPEC_EXAMPLE


def _text(segments):
    return "".join(s for s, _ in segments)


def test_highlight_spans_cover_text_exactly():
    text = "Great phone. Delivery was LATE and support was rude."
    segs = highlight_spans(text, [("delivery was late", "late"), ("support was rude", "rude")])
    assert _text(segs) == text
    assert ("Delivery was LATE", "late") in segs  # case-insensitive match keeps original casing
    assert ("support was rude", "rude") in segs
    assert segs[0] == ("Great phone. ", None)


def test_highlight_spans_merge_overlaps_and_skip_missing():
    text = "the refund still has not arrived"
    segs = highlight_spans(
        text, [("the refund still has not arrived", "A"), ("refund still", "B"), ("not in text", "C")]
    )
    assert segs == [(text, "A + B")]


def test_highlight_spans_sequential_finds_repeated_clauses():
    text = "It broke. It broke."
    segs = highlight_spans(text, [("It broke", "first"), ("It broke", "second")], sequential=True)
    assert _text(segs) == text
    assert [c for _, c in segs if c] == ["first", "second"]


def test_parse_stars():
    assert parse_stars(NOT_GIVEN) is None
    assert parse_stars(None) is None
    assert parse_stars("4") == 4
    with pytest.raises(ValueError):
        parse_stars("9")


def test_analyze_view_on_spec_example(trained_model):
    view = analyze_view(trained_model, SPEC_EXAMPLE, "5")
    assert set(view) == set(VIEW_KEYS)
    result = view["result"]
    assert result["feedback_type"]["label"] == "mixed"
    assert result["rating"]["stars_given"] == 5
    # The page shows all four objectives.
    assert "Rating from text" in view["summary"]
    assert "Feedback type" in view["summary"]
    assert "Route to department" in view["summary"]
    assert "Late delivery" in view["summary"]
    assert set(view["rating"]) == {"1 star", "2 stars", "3 stars", "4 stars", "5 stars"}
    assert abs(sum(view["rating"].values()) - 1) < 1e-3
    # Every issue is highlighted where it occurs, and the highlight covers the text exactly.
    assert _text(view["issue_spans"]) == SPEC_EXAMPLE
    highlighted = {c for _, c in view["issue_spans"] if c}
    assert highlighted and all(c in ISSUE_COLOR_MAP or " + " in c for c in highlighted)
    assert list(view["issues"]["Issue"]) == [i["label"] for i in result["issues"]]
    assert "Delivery" in set(view["departments"]["Department"])
    assert _text(view["clause_spans"]) == SPEC_EXAMPLE


def test_analyze_view_flags_star_mismatch(trained_model):
    view = analyze_view(trained_model, "Terrible. It broke on day one and support never replied.", "5")
    assert view["result"]["rating"]["discrepancy"] is True
    assert "Star/text mismatch" in view["summary"]


def test_analyze_view_escapes_html(trained_model):
    view = analyze_view(trained_model, "<script>alert(1)</script> arrived late", None)
    assert "<script>" not in view["summary"]


def test_analyze_view_empty_input(trained_model):
    view = analyze_view(trained_model, "   ", None)
    assert view["summary"] == EMPTY_HTML
    assert view["rating"] is None and view["result"] == {}
    assert view["issues"].empty and view["departments"].empty


def test_examples_are_well_formed():
    assert len(EXAMPLES) >= 4
    for text, stars in EXAMPLES:
        assert text.strip()
        parse_stars(stars)


def test_issue_color_map_covers_taxonomy():
    assert len(ISSUE_COLOR_MAP) == len(ISSUES)


def test_model_card_uses_metrics(tmp_path):
    assert "How it works" in model_card_markdown(tmp_path / "missing.json")
    assert "How good is it" not in model_card_markdown(tmp_path / "missing.json")


def test_load_model_without_training(saved_model, tmp_path):
    assert load_model(saved_model, train_if_missing=False) is not None
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib", train_if_missing=False)


def test_cli_has_demo_command():
    args = build_parser().parse_args(["demo", "--port", "7861", "--host", "0.0.0.0"])
    assert (args.port, args.host, args.share) == (7861, "0.0.0.0", False)


def test_build_demo(trained_model):
    gr = pytest.importorskip("gradio")
    from review_nlp.demo import build_demo

    demo = build_demo(trained_model)
    assert isinstance(demo, gr.Blocks)
