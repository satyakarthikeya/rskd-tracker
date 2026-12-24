"""The waiting line. One background worker handles clips one at a time, so the API stays quick."""
import logging
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

from .pipeline import track_clip
from .video import BadClip

MAX_WAITING = 5
KEEP_SECONDS = 3600  # results are deleted an hour after they finish

log = logging.getLogger("uvicorn.error")


class Busy(Exception):
    pass


class Jobs:
    def __init__(self, folder, make_detector):
        self.folder = Path(folder)
        self.make_detector = make_detector
        self.ready = False  # becomes True once the detector is loaded
        self.jobs = {}  # kept in memory: a restart forgets them
        self.waiting = queue.Queue(MAX_WAITING)

    def start(self):
        threading.Thread(target=self._work, daemon=True).start()

    def new_folder(self):
        """A fresh job ID and a folder to save its upload in."""
        job_id = uuid.uuid4().hex
        folder = self.folder / job_id
        folder.mkdir(parents=True)
        return job_id, folder

    def add(self, job_id):
        self.jobs[job_id] = {"status": "queued", "progress": 0, "tracks": [], "error": None}
        try:
            self.waiting.put_nowait(job_id)
        except queue.Full:
            del self.jobs[job_id]
            raise Busy from None

    def get(self, job_id):
        return self.jobs.get(job_id)

    def result(self, job_id):
        return self.folder / job_id / "result.mp4"

    def discard(self, job_id):
        self.jobs.pop(job_id, None)
        shutil.rmtree(self.folder / job_id, ignore_errors=True)

    def _work(self):
        try:
            detector = self.make_detector()
        except Exception:
            log.exception("The person detector could not be loaded")
            return
        self.ready = True
        while True:
            job_id = self.waiting.get()
            self._run(job_id, detector)
            self._forget_old()

    def _run(self, job_id, detector):
        job = self.jobs[job_id]
        source = self.folder / job_id / "upload"
        job["status"] = "processing"

        def progress(share):
            job["progress"] = min(99, int(100 * share))  # 100 only when the file is complete

        try:
            job["tracks"] = track_clip(source, self.result(job_id), detector, progress)
            job.update(status="done", progress=100)
        except BadClip as problem:
            job.update(status="failed", error=str(problem))
        except Exception:
            log.exception("Job %s failed", job_id)
            job.update(status="failed", error="Something went wrong while tracking this clip.")
        finally:
            job["finished"] = time.monotonic()
            source.unlink(missing_ok=True)  # the original clip is not needed any more

    def _forget_old(self):
        limit = time.monotonic() - KEEP_SECONDS
        for job_id, job in list(self.jobs.items()):
            if job.get("finished", limit) < limit:
                self.discard(job_id)
