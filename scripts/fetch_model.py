"""Download the YOLOX-Tiny person detector (Apache 2.0) and check it is the exact file we tested."""
import hashlib
import urllib.request
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "yolox_tiny.onnx"
URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"


def main():
    if not MODEL.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("The downloaded model is not the expected file. Try again.")
        MODEL.parent.mkdir(exist_ok=True)
        MODEL.write_bytes(data)
    print("ready", MODEL)


if __name__ == "__main__":
    main()
