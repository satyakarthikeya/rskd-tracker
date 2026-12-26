# Keep the ID: tracking people from a moving camera

Upload a clip of up to 20 seconds. You get it back with a box and an ID on each person,
and a list of when each ID was first and last seen.

## Run it

You need Docker with about 8 GB of memory. No GPU.

```
git clone https://github.com/satyakarthikeya/rskd-tracker.git
cd rskd-tracker
docker compose up
```

Open <http://localhost:8080> and upload `samples/walking_street_20s.mp4`. Try `samples/broken.mp4`
to see an error message. The first start needs internet and builds a 1 GB image, so it can take
a while. After that it runs offline.

## Use the API

In Windows PowerShell, type `curl.exe` instead of `curl`.

```
curl -F "file=@samples/walking_street_20s.mp4" http://localhost:8080/track
{"job_id":"72d8...","status_url":"/track/72d8..."}

curl http://localhost:8080/track/72d8...
{"job_id":"72d8...","status":"done","progress":100,"error":null,"video_url":"/track/72d8.../video",
 "tracks":[{"id":1,"first_seen":0.1,"last_seen":1.2}, ...]}
```

`GET /health` gives the tracker version and whether it is ready. Results are deleted after about an hour.

## How it works

Page → nginx gateway → tracking service → background worker. For each frame, the worker:

1. finds people with YOLOX-Tiny (`service/detector.py`)
2. measures how the camera moved (`tracker/camera_motion.py`)
3. predicts where each known person should be now (`tracker/kalman.py`)
4. matches predictions to boxes by overlap (`tracker/association.py`)
5. starts and ends tracks (`tracker/tracker.py`). A person hidden for up to 2 seconds can get
   the same ID back. After that they get a new one.

## Results

One improvement: **camera motion correction**. Settings were tuned on MOT17-02 and 10, then frozen
([SEQUENCES.md](SEQUENCES.md)). These are the test sequences, scored with TrackEval on the
detections supplied with MOT17.

| VERSION | SEQUENCE | HOTA | IDF1 | MOTA | ID SWITCHES |
|---|---|---|---|---|---|
| Baseline | still camera (MOT17-04) | 54.9 | 65.2 | 53.2 | 28 |
| Baseline | moving camera (MOT17-13) | 37.9 | 49.0 | 43.5 | 174 |
| With camera motion correction | still camera (MOT17-04) | 54.9 | 65.2 | 53.2 | 28 |
| With camera motion correction | moving camera (MOT17-13) | **47.8** | **60.2** | **49.1** | **92** |

IDF1 matters most here, because it measures how much of the time each person keeps the right ID.
Measured on a Ryzen 7 5800H laptop with 16 GB of memory, CPU only. On it, the 20-second sample
takes about 44 seconds in Docker. Three ID switches are explained with pictures in
[docs/id_switches.md](docs/id_switches.md).

## One decision and what it cost

I corrected for camera motion because, on a moving camera, the whole picture slides and the
predictions end up in the wrong place. It cut ID switches from 174 to 92. The cost is time: tracking
went from 2.5 to 19.0 ms per frame, and on a still camera (5.1 to 20.3 ms) that time buys nothing.

## What still fails

- **Similar positions:** matching uses position only, so a nearer person can take a hidden person's ID.
- **Picture edges:** a person cut off by the edge teaches the tracker a wrong speed and size.
- **Small or hidden people:** the small detector misses many. On the tuning sequences, average IDF1
  was 29 with YOLOX-Tiny and 49 with the MOT17 detections. The table above does not include this loss.
  With YOLOX-Tiny boxes on MOT17-13, camera correction hardly helps: IDF1 goes from 22.4 to 24.0,
  and ID switches from 28 to 29.
- **The number of IDs is not a head count:** someone lost for too long is counted again.
- **One clip at a time:** up to five more can wait, and a restart forgets all jobs.

## Repeat the measurements

Needs Python 3.11 and Git. Downloads about 60 MB of data.

```
python -m venv .venv
.venv\Scripts\activate            (Linux or Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
python scripts/fetch_model.py
python scripts/fetch_data.py
python -m pytest
python scripts/evaluate.py --test
```

A message about BURST and `pycocotools` is harmless: that part of TrackEval is not used here.

Three extra scripts, run the same way:

- `python demo.py`: baseline and improved tracker side by side, in a window
- `python crowd_timing.py`: time per step with 20 and 500 people
- `python frame_rate_test.py`: what happens when frames arrive less often

## Work by others

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) detector (Apache 2.0)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) scoring code
- [MOT17](https://motchallenge.net/data/MOT17/) data (CC BY-NC-SA 3.0), downloaded by script, not stored here
  except for the ID switch pictures
- Ideas from [SORT](https://arxiv.org/abs/1602.00763) (baseline) and
  [BoT-SORT](https://arxiv.org/abs/2206.14651) (camera motion); the tracking code
  was written for this project, not copied from them
- SciPy solves the matching step, and OpenCV finds the camera movement
- Sample video by Walking China (CC BY 3.0), see [samples/README.md](samples/README.md)

## AI help

Claude Code helped write the code and the text. I chose the direction, with camera motion correction
as the one improvement. I also checked the work and looked for ways to improve it. The results were
checked with the tests, by scoring the ground truth against itself (100 on every metric), and by
running everything from a fresh clone.
