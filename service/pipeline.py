"""One clip from start to finish: find people, give them IDs, draw the result."""
import cv2
import numpy as np

from tracker.camera_motion import CameraMotion
from tracker.camera_tracker import CameraMotionTracker
from tracker.tracker import Settings

from .detector import SCORE_LIMIT
from .video import BadClip, VideoWriter, check_clip, read_frames


def track_clip(source, result, detector, on_progress=lambda share: None):
    """Write the annotated clip to `result` and return the list of tracks.

    on_progress is called after every frame with the share done, from 0 to 1.
    """
    seconds, fps = check_clip(source)
    tracker = CameraMotionTracker(Settings(min_score=SCORE_LIMIT))
    motion = CameraMotion()
    seen = {}  # ID -> [first, last] time it was visible, in seconds
    number = -1
    with VideoWriter(result, fps) as video:
        for number, image in enumerate(read_frames(source, fps)):
            boxes, scores = detector(image)
            warp = motion.update(image, boxes)
            for track_id, box, _ in tracker.update(boxes, scores, 1 / fps, warp):
                seen.setdefault(track_id, [number / fps, 0])[1] = number / fps
                draw(image, track_id, box)
            video.write(image)
            on_progress(min(1.0, (number + 1) / (seconds * fps)))
    if number < 0:
        raise BadClip("We could not read any picture from this video. It may be damaged.")
    return [
        {"id": track_id, "first_seen": round(first, 2), "last_seen": round(last, 2)}
        for track_id, (first, last) in sorted(seen.items())
    ]


def draw(image, track_id, box):
    """Draw a box and its ID, in a colour that stays the same for that ID."""
    hue = track_id * 67 % 180  # neighbouring IDs get very different colours
    colour = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    x1, y1, x2, y2 = (int(v) for v in box)
    size = max(0.5, image.shape[0] / 900)
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
    (width, height), _ = cv2.getTextSize(str(track_id), cv2.FONT_HERSHEY_SIMPLEX, size, 2)
    top = max(y1, height + 8)
    cv2.rectangle(image, (x1, top - height - 8), (x1 + width + 6, top), colour, -1)
    cv2.putText(image, str(track_id), (x1 + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 2)
