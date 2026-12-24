"""Check, read and write video files, using the ffmpeg program for all three.

ffmpeg turns every phone upright, copes with uneven frame times by handing us evenly
spaced frames, and writes H.264, which browsers can play.
"""
import re
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

MAX_SECONDS = 20
MAX_FPS = 30  # faster clips are thinned out to save time
MAX_SIDE = 1280  # larger frames are shrunk to save time
LARGEST_SOURCE_SIDE = 4096

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Only plain video files. Playlist formats could make ffmpeg open other files or websites.
SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "mov,mp4,matroska,webm,avi"]


class BadClip(Exception):
    """The clip cannot be used. The message is written for the person who uploaded it."""


def check_clip(path):
    """Returns (seconds, frames per second) or raises BadClip.

    This only counts packets, which is quick; seconds can be a few frames short.
    """
    unreadable = BadClip("This file is not a video we can read. Please use MP4, MOV, WebM or AVI.")
    command = [FFMPEG, "-hide_banner", "-nostats", *SAFE_INPUT, "-i", str(path)]
    command += ["-map", "0:v:0", "-c", "copy", "-progress", "pipe:1", "-f", "null", "-"]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise unreadable from None
    about = done.stderr.decode(errors="replace")
    times = re.findall(rb"out_time_us=(\d+)", done.stdout)
    counts = re.findall(rb"frame=\s*(\d+)", done.stdout)
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", about)
    if done.returncode or not times or not counts or not size:
        raise unreadable
    seconds, frames = int(times[-1]) / 1e6, int(counts[-1])
    if frames < 2 or seconds <= 0:
        raise BadClip("This clip has no moving picture. Please upload a video.")
    if seconds > MAX_SECONDS + 0.5:  # allow for clips cut a few frames late
        raise BadClip(f"This clip is {seconds:.0f} seconds long. The limit is {MAX_SECONDS} seconds.")
    if max(int(size[1]), int(size[2])) > LARGEST_SOURCE_SIDE:
        raise BadClip(f"This video is too large. The limit is {LARGEST_SOURCE_SIDE} pixels per side.")
    stated = re.search(r"([\d.]+) fps", about)
    fps = float(stated[1]) if stated and float(stated[1]) > 0 else frames / seconds
    return seconds, float(np.clip(fps, 1, MAX_FPS))


def read_frames(path, fps):
    """Yield every frame as a BGR image, evenly spaced at `fps`."""
    shrink = f"scale='min({MAX_SIDE},iw)':'min({MAX_SIDE},ih)'"
    shrink += ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    command = [FFMPEG, "-v", "error", *SAFE_INPUT, "-i", str(path), "-map", "0:v:0"]
    command += ["-t", str(MAX_SECONDS + 1), "-vf", f"fps={fps},{shrink}"]
    command += ["-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"]
    # ffmpeg's own error messages go to the service log.
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    try:
        header = process.stdout.readline().split()  # e.g. YUV4MPEG2 W1280 H720 F30:1 ...
        if not header:
            return
        width, height = int(header[1][1:]), int(header[2][1:])
        while process.stdout.readline():  # each frame starts with the word FRAME
            data = process.stdout.read(width * height * 3 // 2)
            if len(data) < width * height * 3 // 2:
                return
            yuv = np.frombuffer(data, np.uint8).reshape(height * 3 // 2, width)
            yield cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    finally:
        process.kill()
        process.stdout.close()
        process.wait()


class VideoWriter:
    """Write BGR images to an MP4 that plays in a browser."""

    def __init__(self, path, fps):
        self.path, self.fps, self.process = path, fps, None

    def write(self, image):
        if self.process is None:
            height, width = image.shape[:2]
            command = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
            command += ["-s", f"{width}x{height}", "-r", str(self.fps), "-i", "-"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
            command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.process.stdin.write(image.tobytes())

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.process:
            self.process.stdin.close()
            if self.process.wait() and not error[0]:
                raise RuntimeError("ffmpeg could not write the result")
