"""Live demo: the base tracker and the improved tracker, side by side.

    python demo.py

Click a video. YOLOX finds the people once, and both trackers get the same boxes, so
every difference you see comes from camera motion correction. For a MOT17 video,
TrackEval compares both with the correct answers when the video ends.
"""
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np

from service.detector import MODEL, SCORE_LIMIT, PersonDetector
from service.pipeline import draw
from tracker.camera_motion import CameraMotion
from tracker.camera_tracker import CameraMotionTracker
from tracker.tracker import Settings, Tracker

ROOT = Path(__file__).resolve().parent
VIDEOS = [*sorted((ROOT / "samples").glob("*20s.mp4")), *sorted((ROOT / "data/videos").glob("*.webm"))]
LABEL_WIDTH = 1920  # MOT17 answers are in pixels of a 1920-wide picture


class Run:
    """One video going through YOLOX and both trackers, frame by frame."""

    def __init__(self, path, detector):
        self.path, self.detector = Path(path), detector
        self.video = cv2.VideoCapture(str(path))
        self.dt = 1 / (self.video.get(cv2.CAP_PROP_FPS) or 30)  # seconds between frames
        settings = Settings(min_score=SCORE_LIMIT)
        self.motion = CameraMotion()
        self.base, self.improved = Tracker(settings), CameraMotionTracker(settings)
        self.frame = 0
        self.rows = {"baseline": [], "improved": []}  # everything each tracker said

    def step(self):
        """Do one frame. Returns the two drawn pictures, or None when the video is over."""
        ok, image = self.video.read()
        if not ok:
            return None
        self.frame += 1
        boxes, scores = self.detector(image)  # 1. find the people
        warp = self.motion.update(image, boxes)  # 2. measure how the camera moved
        tracks = {  # 3. give each person an ID, without and with the correction
            "baseline": self.base.update(boxes, scores, self.dt),
            "improved": self.improved.update(boxes, scores, self.dt, warp),
        }
        pictures = []
        to_label = LABEL_WIDTH / image.shape[1]
        for name, people in tracks.items():
            picture = image.copy()
            for track_id, box, score in people:
                draw(picture, track_id, box)
                x1, y1, x2, y2 = box * to_label
                self.rows[name].append([self.frame, track_id, x1, y1, x2 - x1, y2 - y1, score])
            pictures.append(picture)
        return pictures

    def ids(self, name):
        return len({row[1] for row in self.rows[name]})

    def report(self):
        """The TrackEval scores, if this video has correct answers to compare with."""
        found = re.match(r"MOT17-\d+-FRCNN", self.path.name)
        if not found or not (ROOT / "data/labels/train" / found[0] / "gt/gt.txt").exists():
            return "Finished. This video has no correct answers, so it cannot be scored."
        from scripts.evaluate import score  # only needed here, so other videos work without it

        lines = [f"{found[0]}, YOLOX boxes", f"{'':<10}{'HOTA':>7}{'IDF1':>7}{'MOTA':>7}{'ID switches':>13}"]
        for name, rows in self.rows.items():
            r = score({found[0]: rows}, f"demo_{name}")[found[0]]
            lines.append(f"{name:<10}{r['HOTA']:7.1f}{r['IDF1']:7.1f}{r['MOTA']:7.1f}{r['IDSW']:13d}")
        return "\n".join(lines)


class Window:
    def __init__(self, root, detector):
        self.root, self.detector, self.run, self.paused = root, detector, None, False
        root.title("Keep the ID: live demo")
        bar = tk.Frame(root)
        bar.pack(pady=8)
        for path in VIDEOS:
            name = path.stem.replace("-FRCNN-raw", "")
            tk.Button(bar, text=name, command=lambda p=path: self.open(p)).pack(side="left", padx=3)
        tk.Button(bar, text="Open a video...", command=self.choose).pack(side="left", padx=3)
        tk.Button(bar, text="Pause / play", command=self.pause).pack(side="left", padx=12)
        self.picture = tk.Label(root)
        self.picture.pack()
        self.text = tk.Label(root, text="Click a video to start.", font=("Consolas", 13), justify="left")
        self.text.pack(padx=20, pady=10)
        self.loop()

    def choose(self):
        path = filedialog.askopenfilename()
        if path:
            self.open(path)

    def open(self, path):
        self.run, self.paused = Run(path, self.detector), False

    def pause(self):
        self.paused = not self.paused

    def loop(self):
        if self.run and not self.paused:
            self.next_frame()
        self.root.after(1 if self.run else 50, self.loop)  # come back for the next frame

    def next_frame(self):
        run, pictures = self.run, self.run.step()
        if pictures:
            self.show(pictures)
            self.text["text"] = (
                f"LEFT: baseline, {run.ids('baseline')} IDs so far     "
                f"RIGHT: with camera correction, {run.ids('improved')} IDs so far     "
                f"time {run.frame * run.dt:.1f} s"
            )
            return
        self.run = None
        if run.frame == 0:
            self.text["text"] = "This file is not a video we can read."
            return
        self.text["text"] = "Scoring..."
        self.root.update_idletasks()  # show the word before the slow part
        self.text["text"] = run.report()

    def show(self, pictures):
        height, width = pictures[0].shape[:2]
        scale = min(760 / width, 600 / height)
        both = np.hstack([cv2.resize(p, None, fx=scale, fy=scale) for p in pictures])
        # Tk can show PPM pictures directly. Keep a reference, or Python throws the picture away.
        self.picture.image = tk.PhotoImage(data=cv2.imencode(".ppm", both)[1].tobytes())
        self.picture["image"] = self.picture.image


if __name__ == "__main__":
    if not MODEL.exists():
        sys.exit("The YOLOX model is missing. Run this first: python scripts/fetch_model.py")
    window = tk.Tk()
    Window(window, PersonDetector())
    window.mainloop()
