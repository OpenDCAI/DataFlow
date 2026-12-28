import json

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("openai")

from dataflow.operators.knowledge_cleaning.generate.mathbook_question_extract import MathBookQuestionExtract


pytestmark = pytest.mark.cpu


def _labels(tmp_path, pages, figures=()):
    folder = tmp_path / "pages"
    folder.mkdir()
    for page in range(pages):
        (folder / f"page_{page}.jpg").touch()
    figure_json = tmp_path / "figures.json"
    figure_json.write_text(json.dumps([{"img_path": path, "page_idx": page} for path, page in figures]))

    images, labels = MathBookQuestionExtract(llm_serving=None).process_input(str(folder), str(figure_json))

    assert [len(group) for group in images] == [len(group) for group in labels]
    return labels


def test_every_page_is_the_main_page_once(tmp_path):
    assert _labels(tmp_path, 3) == [["page_0", "page_1"], ["page_1", "page_2"], ["page_2"]]


def test_single_page_book(tmp_path):
    assert _labels(tmp_path, 1, [("figures/0.jpg", 0)]) == [["page_0", "0.jpg"]]


def test_figures_follow_their_pages(tmp_path):
    figures = [("figures/0.jpg", 0), ("figures/1.jpg", 1)]

    assert _labels(tmp_path, 2, figures) == [["page_0", "page_1", "0.jpg", "1.jpg"], ["page_1", "1.jpg"]]
