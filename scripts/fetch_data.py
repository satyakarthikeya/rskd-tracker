"""Download the MOT17 labels, the chosen preview videos and a pinned TrackEval."""
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SITE = "https://motchallenge.net"
SEQUENCES = ["02", "04", "10", "13"]
TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    part.replace(dest)  # a broken download never looks finished
    print("got ", dest.name)


def fetch_trackeval() -> None:
    dest = ROOT / "third_party" / "TrackEval"
    if dest.exists():
        print("have TrackEval")
        return
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    git = ["git", "-C", str(dest)]
    url = "https://github.com/JonathonLuiten/TrackEval"
    subprocess.run([*git, "fetch", "-q", "--depth", "1", url, TRACKEVAL_COMMIT], check=True)
    subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    print("got  TrackEval")


def main() -> None:
    jobs = [(f"{SITE}/data/MOT17Labels.zip", DATA / "MOT17Labels.zip")]
    for seq in SEQUENCES:
        name = f"MOT17-{seq}-FRCNN-raw.webm"
        jobs.append((f"{SITE}/sequenceVideos/{name}", DATA / "videos" / name))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda job: download(*job), jobs))
    if not (DATA / "labels" / "train").exists():
        with zipfile.ZipFile(DATA / "MOT17Labels.zip") as archive:
            archive.extractall(DATA / "labels")
    fetch_trackeval()


if __name__ == "__main__":
    main()
