"""The tracking service.

    POST /track                 upload a clip, get a job ID
    GET  /track/{job_id}        progress, then the list of tracks and a link to the clip
    GET  /track/{job_id}/video  the annotated clip
    GET  /health                tracker version and whether the service is ready
"""
import os
import shutil
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile

from .detector import PersonDetector
from .jobs import Busy, Jobs
from .video import BadClip, check_clip

VERSION = "1.0.0"
MAX_UPLOAD_MB = 200
UPLOAD_FORM = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def create_app(make_detector=PersonDetector, folder=None):
    folder = folder or os.environ.get("JOBS_DIR") or tempfile.mkdtemp(prefix="tracks-")
    jobs = Jobs(folder, make_detector)

    @asynccontextmanager
    async def lifespan(app):
        jobs.start()
        yield

    app = FastAPI(title="Keep the ID", version=VERSION, lifespan=lifespan)

    @app.get("/health")
    def health():
        body = {"tracker_version": VERSION, "ready": jobs.ready}
        return JSONResponse(body, status_code=200 if jobs.ready else 503)

    @app.post("/track", status_code=202, openapi_extra=UPLOAD_FORM)
    async def track(request: Request):
        if not jobs.ready:
            raise HTTPException(503, "The service is still starting. Please try again in a moment.")
        # Check the size before reading anything, so a huge upload costs us nothing.
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            raise HTTPException(411, "The upload must state its size (Content-Length).")
        if int(size) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"This file is too big. The limit is {MAX_UPLOAD_MB} MB.")
        if not request.headers.get("content-type", "").startswith("multipart/form-data"):
            raise HTTPException(400, "Send the video as a form upload, in a field called 'file'.")
        async with request.form(max_files=1) as form:
            clip = next((v for v in form.values() if isinstance(v, UploadFile)), None)
            if clip is None or not clip.size:
                raise HTTPException(400, "No video was sent. Please choose a file.")
            job_id = await run_in_threadpool(save_and_queue, clip.file)
        return {"job_id": job_id, "status_url": f"/track/{job_id}"}

    def save_and_queue(file):
        job_id, job_folder = jobs.new_folder()
        try:
            with open(job_folder / "upload", "wb") as out:
                shutil.copyfileobj(file, out, 1 << 20)
            check_clip(job_folder / "upload")
            jobs.add(job_id)
        except BadClip as problem:
            jobs.discard(job_id)
            raise HTTPException(400, str(problem)) from None
        except Busy:
            jobs.discard(job_id)
            raise HTTPException(503, "Too many clips are waiting. Please try again soon.") from None
        except Exception:
            jobs.discard(job_id)
            raise
        return job_id

    def find(job_id):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "There is no job with this ID. It may have expired.")
        return job

    @app.get("/track/{job_id}")
    def status(job_id: str):
        job = find(job_id)
        done = job["status"] == "done"
        return {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "error": job["error"],
            "video_url": f"/track/{job_id}/video" if done else None,
            "tracks": job["tracks"],
        }

    @app.get("/track/{job_id}/video")
    def video(job_id: str):
        if find(job_id)["status"] != "done":
            raise HTTPException(409, "This clip is not finished yet.")
        return FileResponse(jobs.result(job_id), media_type="video/mp4")

    return app


app = create_app()
