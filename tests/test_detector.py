import numpy as np
import pytest

from service.detector import MODEL, PersonDetector, make_grid, shrink

needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_model.py first")


def test_shrink_keeps_the_shape_and_pads_with_grey():
    blob, scale = shrink(np.zeros((540, 960, 3), np.uint8), 416)
    assert blob.shape == (1, 3, 416, 416)
    assert scale == pytest.approx(416 / 960)
    assert (blob[0, :, :234] == 0).all() and (blob[0, :, 234:] == 114).all()


def fake_answer(people, shape=(3549, 85)):
    """The model's raw answer when it sees `people`: [(row, score, class), ...]."""
    raw = np.zeros((1, *shape), np.float32)
    for row, score, kind in people:
        raw[0, row, :4] = [0.5, 0.5, np.log(5), np.log(10)]  # 5 x 10 cells, mid-cell
        raw[0, row, 4], raw[0, row, 5 + kind] = 1, score
    return raw


@needs_model
def test_answer_is_turned_into_pixels_and_other_classes_are_dropped():
    detector = PersonDetector()
    grid, _ = make_grid(416)
    row = 20 * 52 + 30  # finest grid: cell x=30, y=20, each cell 8 pixels
    assert grid[row].tolist() == [30, 20]

    class Fake:
        def run(self, *_):
            return [fake_answer([(row, 0.9, 0), (row + 1, 0.8, 0), (row + 15, 0.9, 2)])]

    detector.session = Fake()
    boxes, scores = detector(np.zeros((832, 832, 3), np.uint8))  # shrunk by half
    # Centre (30.5, 20.5) cells * 8 / 0.5 = (488, 328); size 80 x 160. The near-copy
    # one cell away is merged and the car (class 2) is ignored.
    assert np.allclose(boxes, [[448, 248, 528, 408]], atol=0.01)
    assert scores == pytest.approx([0.9])


@needs_model
def test_empty_picture_has_no_people():
    boxes, scores = PersonDetector()(np.full((540, 960, 3), 114, np.uint8))
    assert boxes.shape == (0, 4) and scores.shape == (0,)
