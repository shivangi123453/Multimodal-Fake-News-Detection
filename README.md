# Multimodal Fake News Detection using Vision-Language Models

Text + image fake news detection with explanations and external evidence retrieval.

## Structure
```
mmfnd/
├── backend/
│   ├── app/model.py        # CLIP two-tower encoders + fusion MLP (Obj 2,3,4,5)
│   ├── app/dataset.py      # CSV dataset loader (Obj 1)
│   ├── app/evidence.py     # Wikipedia / Google Fact Check retrieval (Obj 6)
│   ├── app/explain.py      # Explanations: signals + optional VLM (Obj 7)
│   ├── app/main.py         # FastAPI server (serves frontend too)
│   ├── train.py            # training (fusion / text_only / image_only)
│   ├── evaluate.py         # baseline comparison (Obj 8)
│   └── make_dummy_data.py  # synthetic data for smoke tests only
└── frontend/index.html     # web UI
```

## Setup
```bash
cd backend
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app (works immediately)
```bash
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000. Without a trained checkpoint it uses a zero-shot CLIP
similarity heuristic (the UI says so). After training, it uses your model.

Optional: `export ANTHROPIC_API_KEY=...` for VLM-written explanations,
`export GOOGLE_FACTCHECK_API_KEY=...` for fact-check retrieval.

## Train on real data
1. Get a dataset (Fakeddit, NewsCLIPpings, MediaEval, Weibo) and convert to CSVs with
   columns `text,image_path,label` (label: real / fake / uncertain). Put images in `data/images/`.
2. Train proposed model and baselines:
```bash
python train.py --train data/train.csv --val data/val.csv --image_root data/images --mode fusion     --out checkpoints/fusion.pt
python train.py --train data/train.csv --val data/val.csv --image_root data/images --mode text_only  --out checkpoints/text.pt
python train.py --train data/train.csv --val data/val.csv --image_root data/images --mode image_only --out checkpoints/image.pt
python evaluate.py --test data/test.csv --image_root data/images --ckpt text_only=checkpoints/text.pt image_only=checkpoints/image.pt fusion=checkpoints/fusion.pt
```
3. Restart the server; it loads `checkpoints/fusion.pt` automatically.

Quick pipeline test: `python make_dummy_data.py` then train with `--epochs 2` (accuracy is meaningless).

## Ideas to extend
Unfreeze the top CLIP layers, add LLaVA/Qwen-VL for generation, add Grad-CAM/attention maps,
OCR for memes, reverse image search for "old image as new event".
