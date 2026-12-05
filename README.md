# KITTI Grid Detector

A custom YOLOv1-style grid object detector built with PyTorch for the **KITTI** dataset (8 traffic classes).

## Project Structure

* `config.py` — Hyperparameters and paths
* `requirements.txt` — Project dependencies
* `app.py` — Streamlit demo app
* `scripts/data_downloader.py` — Downloads images & YOLO labels from `data/kitti.ndjson`
* `scripts/dataset.py` — Maps annotations to an `8 x 16` target grid
* `scripts/model.py` — `KittiGridDetector` (ResNet18 backbone + custom conv head) and `DetectionLoss`
* `scripts/utils.py` — Decodes grid outputs into bounding boxes
* `scripts/train.py` — Training loop (sanity check), logging, and mAP@0.5 evaluation

## Quickstart

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Linux/macOS:
   source venv/bin/activate
   # Windows:
   venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download data:**
    Place a fresh kitti.ndjson file from Ultralytics KITTI (https://platform.ultralytics.com/ultralytics/datasets/kitti?utm_source=docs&utm_medium=card) into data/ and run:

    ```bash
    python3 -m scripts/data_downloader.py
    ```
4. **Run training (Sanity Check):**
    ```bash
    python -m scripts.train
    ```
    Logs and checkpoints are saved to outputs/ and checkpoints/.

5. **Launch demo app:**
    ```bash
    streamlit run app.py
    ```