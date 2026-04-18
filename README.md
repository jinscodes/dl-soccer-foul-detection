# dl-soccer-foul-detection

Multi-View Foul Recognition on SoccerNet-MVFoul, focused on **Pushing** and **Tackle** actions in the penalty box.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio          # MPS included on Apple Silicon
pip install -r requirements.txt
```

## Project Structure

```
.
├── config/
│   └── classes.py          # Label index mappings (action, severity, bodypart)
├── data/
│   ├── raw/
│   │   ├── Train/          # Labels-v2.json + action_*/clip_*.mp4
│   │   ├── Valid/
│   │   ├── Test/
│   │   └── challenge/
│   └── processed/          # Cached tensors / pre-extracted features
├── models/
│   ├── checkpoints/        # Training checkpoints (.pth.tar)
│   └── pretrained/         # Downloaded pretrained weights
├── scripts/
│   ├── download_data.py    # SoccerNet download helper
│   └── load_data.py        # Dataset + DataLoader (filter Pushing/Tackle)
├── notebooks/              # Exploratory Jupyter notebooks
├── logs/                   # Training logs / TensorBoard
└── requirements.txt
```

## Data Download

```bash
export SOCCERNET_PASSWORD="<your_password>"   # from soccer-net.org/data
python scripts/download_data.py --output_dir data/raw --resolution 720p
```

## Load & Inspect Annotations

```bash
python scripts/load_data.py --data_root data/raw --splits train valid
```

## Labels Schema

Each action in `Labels-v2.json` has two independent labels:

| Task | Classes |
|------|---------|
| Action class | Tackling, Standing tackling, High leg, Holding, **Pushing**, Elbowing, Challenge, Dive |
| Offence+Severity | No offence, Offence+No card, Offence+Yellow card, Offence+Red card |

## Device

MPS (Apple Silicon) is automatically selected when available; falls back to CPU.
