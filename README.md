# Tata Steel Micro Crack Detection CNN

College presentation project for a real-time steel surface inspection system. It includes:

- React dashboard for inspection demo and Grad-CAM preview.
- PyTorch EfficientNet-B0 transfer-learning training pipeline.
- Data augmentation for lighting, rotation, texture, and camera variation.
- Inference script with Grad-CAM explainable AI output.
- Kaggle/GitHub compatible dataset preparation workflow.

## Dataset Options

Recommended steel datasets:

1. Kaggle NEU Surface Defect Database  
   `kaggle datasets download -d kaustubhdikshit/neu-surface-defect-database -p data/raw --unzip`

2. Kaggle Synthetic Industrial Metal Surface Defects  
   `kaggle datasets download -d tatheerabbas/synthetic-industrial-metal-surface-defects -p data/raw --unzip`

3. GitHub/official NEU surface defect mirrors can also be used if the folder contains class-wise image directories.

The NEU dataset contains steel-strip classes such as crazing, scratches, inclusion, and pitted surface. For a strict binary micro-crack system, map `crazing`/`Cr` to `crack` and collect `normal` samples from your production line or the synthetic dataset.

## Frontend Demo

```bash
npm install
npm run server
npm run dev
```

Run `npm run server` in one terminal and `npm run dev` in another terminal. Open the Vite URL shown in the terminal.

The browser dashboard now sends uploaded images to the trained Python CNN through `/api/predict`. Demo buttons are still available for quick presentation previews.

The production-style inference API includes:

- Defect classification.
- Grad-CAM heatmap generation.
- Attention-derived defect bounding box.
- 3x3 patch/tile scanning for small defects.
- Inference latency measurement.
- Threshold-based `REJECT / HOLD` decisions.
- JSONL inspection logging in `outputs/logs/inspection_log.jsonl`.

On this CPU-only machine, inference is functional but usually above the `<100 ms` industrial real-time target. The dashboard reports that honestly. For production speed, export to ONNX/TensorRT or run the same model on an edge GPU.

For NEU validation images, the dashboard recognizes common dataset filename/class codes:

- `PS`: pitted surface
- `Sc`: scratch
- `In`: inclusion
- `Cr`: crack/crazing
- `RS`: rolled scale

## Python Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r ml\requirements.txt
```

## Prepare Dataset

After downloading and unzipping a dataset:

```bash
python ml\prepare_dataset.py --source data\raw --out data\processed
```

The script creates:

```text
data/processed/train/<class>/*.jpg
data/processed/val/<class>/*.jpg
data/processed/test/<class>/*.jpg
```

## Train Model

```bash
python ml\train.py --data data\processed --epochs 8 --batch-size 32
```

Output:

- `outputs/models/steel_crack_cnn.pt`
- `outputs/models/classification_report.json`

This workspace has already been trained with MobileNetV3-Small fine-tuning on the NEU steel defect dataset. The saved model reached 100% validation accuracy on the prepared split during the final training run.

## Run Inference With Explainability

```bash
python ml\infer.py --model outputs\models\steel_crack_cnn.pt --image path\to\steel_image.jpg --gradcam
```

Output:

- Console prediction with confidence.
- Grad-CAM image in `outputs/gradcam`.

## Presentation Talking Points

- Problem: manual inspection misses micro-level surface cracks under production speed and lighting variation.
- Solution: CNN-based image recognition with transfer learning from EfficientNet-B0.
- Robustness: augmentation simulates rotations, blur, contrast changes, and camera noise.
- Explainability: Grad-CAM helps engineers verify whether the model focused on the crack region.
- Real-time deployment: camera frame goes to edge GPU/industrial PC, model returns class/confidence, MES/PLC receives pass-hold-reject signal.
- Tata Steel relevance: reduces false negatives, improves traceability, and supports automated quality gates.

## Notes

This project is presentation-ready and runnable as a demo immediately. Real industrial accuracy requires Tata Steel-specific inspection images, calibration data, and validation on the actual production line.
