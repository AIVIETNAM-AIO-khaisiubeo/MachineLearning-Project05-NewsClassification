"""Tests for the highlighted post in the app. Run with: pytest"""

import re
import sys

from newsclf.config import ROOT_DIR

sys.path.insert(0, str(ROOT_DIR / "app"))  # the app is not part of the package

from highlight import clear_weights, highlight_html


def highlighted(page: str) -> list[str]:
    return re.findall(r"<mark[^>]*>(.*?)</mark>", page)


def test_words_get_the_colour_of_their_side():
    page = highlight_html("The goalie bought a car", [("goalie", 0.4), ("car", -0.1)])
    assert '<mark class="for strong" title="weight +0.400">goalie</mark>' in page
    assert '<mark class="against light" title="weight -0.100">car</mark>' in page


def test_every_occurrence_is_found_in_any_case_but_only_as_a_whole_word():
    page = highlight_html("Puck, PUCK! puck-drop puckish", [("puck", 0.2)])
    assert highlighted(page) == ["Puck", "PUCK", "puck"]


def test_the_text_itself_does_not_change():
    text = "if (a < b)\n    printf(\"%d & more\\n\", x_1);\n\nSee you don't"
    page = highlight_html(text, [("printf", 0.3), ("b", -0.2), ("x_1", 0.1)])
    without_tags = re.sub(r"<[^>]+>", "", page)
    assert without_tags.replace("&lt;", "<").replace("&quot;", '"').replace("&#x27;", "'").replace(
        "&amp;", "&") == text


def test_html_in_a_post_is_shown_and_not_executed():
    page = highlight_html("<script>alert(1)</script> <b>hi</b>", [("script", 0.5)])
    assert "<script" not in page and "<b>" not in page
    assert highlighted(page) == ["script", "script"]


def test_words_after_the_limit_of_the_model_are_grey():
    page = highlight_html("puck one two puck three", [("puck", 0.5)], words_read=3)
    assert highlighted(page) == ["puck"]
    assert '<span class="unread">puck three</span>' in page


def test_no_grey_part_when_everything_is_read():
    assert "unread" not in highlight_html("puck one two", [("puck", 0.5)], words_read=3)
    assert "unread" not in highlight_html("puck one two", [("puck", 0.5)])


def test_words_that_hardly_matter_are_left_out():
    assert clear_weights([("puck", 0.5), ("ice", -0.06), ("the", 0.01)]) == [("puck", 0.5), ("ice", -0.06)]
    assert clear_weights([("volkswagen", -0.0), ("raclette", 0.0002)]) == []
    assert clear_weights([]) == []
