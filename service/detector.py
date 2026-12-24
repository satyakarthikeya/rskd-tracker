"""Find people in one frame with YOLOX-Tiny, a small pretrained detector (not our work).

Model: github.com/Megvii-BaseDetection/YOLOX, Apache 2.0, run with ONNX Runtime on the CPU.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

MODEL = Path(__file__).resolve().parents[1] / "models" / "yolox_tiny.onnx"
PERSON = 0  # class number in the COCO list the model was trained on
SCORE_LIMIT = 0.5  # the tracker's min_score for these boxes; see results/tuning_detector.txt


class PersonDetector:
    def __init__(self, model=MODEL, min_score=0.1, max_overlap=0.6, threads=4):
        """min_score only removes hopeless boxes; the tracker applies its own limit."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads  # 4 was fastest in Docker; using all 16 was slowest
        self.session = onnxruntime.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]
        self.grid, self.stride = make_grid(self.size)
        self.min_score = min_score
        self.max_overlap = max_overlap

    def __call__(self, image):
        """Returns (boxes N x 4 [x1, y1, x2, y2] in image pixels, scores N)."""
        blob, scale = shrink(image, self.size)
        raw = self.session.run(None, {self.input: blob})[0][0]
        scores = raw[:, 4] * raw[:, 5 + PERSON]
        keep = scores >= self.min_score
        raw, scores = raw[keep], scores[keep]
        # The model answers in grid cells; turn that into pixels of the original image.
        centre = (raw[:, :2] + self.grid[keep]) * self.stride[keep] / scale
        size = np.exp(raw[:, 2:4]) * self.stride[keep] / scale
        boxes = np.hstack([centre - size / 2, centre + size / 2])
        height, width = image.shape[:2]
        boxes = boxes.clip(0, [width, height, width, height])
        # The model often reports one person several times; keep the best box of each group.
        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        best = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.min_score, self.max_overlap)
        best = np.asarray(best, dtype=int).reshape(-1)
        return boxes[best], scores[best]


def shrink(image, size):
    """Fit the image into a size x size square, padding the rest with grey."""
    scale = min(size / image.shape[0], size / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    square = np.full((size, size, 3), 114, np.uint8)
    square[: small.shape[0], : small.shape[1]] = small[:size, :size]
    return square.transpose(2, 0, 1)[None].astype(np.float32), scale


def make_grid(size):
    """The model looks at the image as three grids, with cells of 8, 16 and 32 pixels."""
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        y, x = np.mgrid[:n, :n]
        cells.append(np.stack([x.ravel(), y.ravel()], axis=1))
        strides.append(np.full((n * n, 1), stride))
    return np.vstack(cells), np.vstack(strides)
