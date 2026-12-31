# Surveillance Vision

> Intelligent monitoring with YOLOv8 detection, ByteTrack tracking, and automated incident logging. Supports RTSP IP cameras and local webcams.

> `ultralytics` depends on PyTorch. On a CPU-only machine install the CPU wheel first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) and then `pip install -r requirements.txt`. The tests mock YOLO, so they run without model weights.

## Features

- YOLOv8 object detection with configurable confidence/IoU
- ByteTrack multi-object tracking across frames
- RTSP camera stream support
- Automatic snapshot saving on high-confidence events
- Configurable via environment variables

## Requirements

- Python 3.8+
- Webcam or RTSP IP camera
- ~500MB free disk space for Ultralytics model weights

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Ultralytics (heavy ~300MB with YOLO model weights)
pip install ultralytics

# 3. Run with local webcam:
python -m src.main

# Or with an RTSP camera:
python -m src.main "rtsp://user:pass@camera:554/stream"
```

## License

MIT
