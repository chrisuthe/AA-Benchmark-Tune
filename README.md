# AA-Benchmark-Tune

Benchmark + tuning harness for Music Assistant's audio-analysis (CLAP) scalars.

## Setup (WSL2 / Linux x86_64)

```bash
python3 -m venv ~/aa-venv && source ~/aa-venv/bin/activate
pip install -e /path/to/music-assistant/server   # editable MA server (torch 2.11 + vendored CLAP)
pip install -e ".[dev]"                       # this harness
```

Datasets live OUTSIDE this repo on the native WSL filesystem (`~/aa-data`), passed via `--data-dir`. See "Datasets" below.

## Datasets

Place on the native WSL filesystem (NOT /mnt/c), outside this repo:

### DEAM (valence/arousal, ~1.3 GB)
Download `DEAM_audio.zip` + `DEAM_Annotations.zip` from https://cvml.unige.ch/databases/DEAM/
and unzip into `~/aa-data/deam/` so you have `~/aa-data/deam/MEMD_audio/<id>.mp3` and
`~/aa-data/deam/annotations/.../static_annotations_averaged_songs_*.csv`.

### MTG-Jamendo (danceability/instrumentalness/acousticness, ~46 GB)
```bash
git clone https://github.com/MTG/mtg-jamendo-dataset.git ~/aa-data/jamendo/mtg-jamendo-dataset
cd ~/aa-data/jamendo/mtg-jamendo-dataset
python3 -m venv dlvenv && source dlvenv/bin/activate
pip install requests tqdm gdown          # skip requirements.txt (pins fail on py3.12)
mkdir -p ~/aa-data/jamendo/audio
python3 scripts/download/download.py --dataset autotagging_moodtheme \
  --type audio-low --from mtg-fast ~/aa-data/jamendo/audio --unpack --remove
deactivate
```

## Run

```bash
source ~/aa-venv/bin/activate
python eval_clap_scalars.py --dataset deam    --data-dir ~/aa-data/deam    --out out/
python eval_clap_scalars.py --dataset jamendo --data-dir ~/aa-data/jamendo --out out/
# fast smoke test on 20 clips:
python eval_clap_scalars.py --dataset deam --data-dir ~/aa-data/deam --limit 20 --out out/
```

Outputs `out/metrics.json`, a console table, and `reliability_*.png` / `hist_*.png`. Binary scalars additionally report `pr_auc` (average precision, MTG-Jamendo's official metric) and `positive_rate` (the no-skill PR-AUC baseline — read `pr_auc` relative to it).

### DEAM split filter

```bash
python eval_clap_scalars.py --dataset deam --data-dir ~/aa-data/deam --deam-split all        # default: all 1802 clips
python eval_clap_scalars.py --dataset deam --data-dir ~/aa-data/deam --deam-split excerpts   # 1744 forty-five-second clips (song_id <= 2000)
python eval_clap_scalars.py --dataset deam --data-dir ~/aa-data/deam --deam-split fullsongs  # 58 full-length songs (song_id >= 2001)
```

`fullsongs` (song_id >= 2001) is the held-out evaluation set commonly cited in DEAM papers; use it when comparing against published results that report on the full-song subset. `excerpts` (song_id <= 2000) covers the 1744 forty-five-second clips. Default `all` uses the entire dataset.

## Running in Docker

The harness ships as a one-shot container: it runs a single eval from env vars, writes results to `/out`, and exits.

### Build & push
```bash
SERVER_REF=feat/clap-score-scalars-extraction sh build.sh <your-registry>/aa-benchmark:latest
docker push <your-registry>/aa-benchmark:latest
```

### Run (env vars)
| env | meaning | default |
|-----|---------|---------|
| `DATASET` | `deam` / `jamendo` (required) | — |
| `DATA_DIR` | dataset path inside the container | `/data/$DATASET` |
| `OUT_DIR` | results path | `/out/$DATASET-<timestamp>` |
| `WORKERS` | parallel processes | CPU count |
| `THREADS_PER_WORKER` | torch threads each | `cores // workers` |
| `PRESET` | `fast`/`balanced`/`thorough` | `balanced` |
| `LIMIT` | cap clips (smoke runs) | unset |
| `DEAM_SPLIT` | `all`/`excerpts`/`fullsongs` | `all` |

### Volumes
- `/data` → your dataset pool (read-only), laid out as `/data/deam/...`, `/data/jamendo/...`.
- `/out` → results (each run lands in its own timestamped folder).

Mount the volumes, set `DATASET` (+ any overrides), and start/recreate the container to run an eval. CLAP weights are baked into the image, so no internet is needed at runtime.
