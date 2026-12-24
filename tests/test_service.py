"""The whole service with a stand-in detector, so it runs in seconds without the model."""
import subprocess
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import app as service_app
from service.app import create_app
from service.video import FFMPEG, read_frames


def find_white_box(image):
    """Stand-in detector: the bright square is the only 'person'."""
    y, x = np.nonzero(image[:, :, 1] > 200)
    if len(x) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    return np.array([[x.min(), y.min(), x.max(), y.max()]], float), np.array([0.9])


def make_clip(path, seconds, *options):
    """Dark video with a white square drifting right."""
    size, fps = (320, 240), 10
    raw = b""
    for i in range(int(seconds * fps)):
        image = np.zeros((size[1], size[0], 3), np.uint8)
        x = 20 + i % 100
        cv2.rectangle(image, (x, 60), (x + 40, 160), (255, 255, 255), -1)
        raw += image.tobytes()
    command = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x240"]
    command += ["-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", *options, str(path)]
    subprocess.run(command, input=raw, check=True)
    return path


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(create_app(lambda: find_white_box, tmp_path_factory.mktemp("jobs"))) as c:
        for _ in range(100):
            if c.get("/health").status_code == 200:
                break
            time.sleep(0.05)
        yield c


def send(client, path):
    return client.post("/track", files={"file": (path.name, path.read_bytes())})


def wait(client, job_id):
    for _ in range(300):
        job = client.get(f"/track/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("the job never finished")


def test_health(client):
    assert client.get("/health").json() == {"tracker_version": "1.0.0", "ready": True}


@pytest.mark.parametrize("name", ["clip.mp4", "clip.webm", "clip.avi", "clip.mov"])
def test_clip_comes_back_with_one_id(client, tmp_path, name):
    answer = send(client, make_clip(tmp_path / name, 3))
    assert answer.status_code == 202
    job = wait(client, answer.json()["job_id"])
    assert (job["status"], job["progress"], job["error"]) == ("done", 100, None)
    assert [t["id"] for t in job["tracks"]] == [1]
    assert job["tracks"][0]["first_seen"] <= 0.3 and job["tracks"][0]["last_seen"] >= 2.7
    result = tmp_path / "result.mp4"
    result.write_bytes(client.get(job["video_url"]).content)
    assert len(list(read_frames(result, 10))) == 30  # nothing lost on the way
    part = client.get(job["video_url"], headers={"Range": "bytes=0-99"})  # lets a page skip ahead
    assert part.status_code == 206 and len(part.content) == 100


def test_sideways_phone_clip_is_turned_upright(tmp_path):
    flat = make_clip(tmp_path / "flat.mp4", 1)
    turned = tmp_path / "turned.mp4"
    subprocess.run(
        [FFMPEG, "-v", "error", "-display_rotation", "90", "-i", flat, "-c", "copy", turned],
        check=True,
    )
    assert next(read_frames(turned, 10)).shape == (320, 240, 3)


def test_bad_inputs_get_a_clear_message(client, tmp_path):
    text = tmp_path / "notes.mp4"
    text.write_text("this is not a video")
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    picture = tmp_path / "picture.jpg"
    cv2.imwrite(str(picture), np.zeros((100, 100, 3), np.uint8))
    playlist = tmp_path / "list.m3u8"
    playlist.write_text("#EXTM3U\n#EXTINF:1,\nhttp://localhost/secret.ts\n#EXT-X-ENDLIST\n")
    cases = [
        (text, "not a video"),
        (empty, "No video"),
        (picture, "not a video"),
        (playlist, "not a video"),
        (make_clip(tmp_path / "long.mp4", 25), "limit is 20 seconds"),
    ]
    for path, message in cases:
        answer = send(client, path)
        assert answer.status_code == 400, path.name
        assert message in answer.json()["detail"], path.name
    assert client.post("/track").status_code == 400


def test_twenty_seconds_is_allowed(client, tmp_path):
    answer = send(client, make_clip(tmp_path / "limit.mp4", 20))
    assert answer.status_code == 202
    assert wait(client, answer.json()["job_id"])["status"] == "done"


def test_too_big_and_unknown_job(client, tmp_path, monkeypatch):
    monkeypatch.setattr(service_app, "MAX_UPLOAD_MB", 0)
    assert send(client, make_clip(tmp_path / "clip.mp4", 1)).status_code == 413
    assert client.get("/track/nothing").status_code == 404
    assert client.get("/track/nothing/video").status_code == 404


def test_video_without_people_is_fine(client, tmp_path):
    dark = tmp_path / "dark.mp4"
    command = [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x240:r=10:d=1"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", dark], check=True)
    job = wait(client, send(client, dark).json()["job_id"])
    assert (job["status"], job["tracks"]) == ("done", [])
