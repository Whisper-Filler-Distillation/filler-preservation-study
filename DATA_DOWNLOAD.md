# Data download guide

Run all commands from the repository root.

## Current workspace status

- **Downloaded:** AMI IHM `test` split, 4 Parquet shards, about 1.3 GB.
- **Present locally:** authorized VoxMM v1.0.0 archives under
  `data/raw/large-dataset/` (metadata, WAV, face tracks, splits, interjection
  list). See [docs/data/VOXMM_INVENTORY.md](docs/data/VOXMM_INVENTORY.md).
- **Pending:** controlled VoxMM prepare/extract, five-video usable-audio pilot,
  and full usable-video audit.
- **Not currently needed:** AMI IHM train/validation unless AMI becomes the
  primary fallback; AMI SDM unless the distant-microphone check is selected.

The AMI download manifest is at
`data/raw/ami/download_manifest.json`. Raw data is intentionally ignored by
git.

## 1. Install download tools

Create/activate the project environment, then install the Python tools:

```bash
python -m pip install -r requirements-data.txt
```

Install `ffmpeg` with the operating-system package manager. On Ubuntu:

```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

The AMI downloader uses the current Hugging Face CLI command, `hf`. If it is
not provided by the Python package in the active environment:

```bash
curl -LsSf https://hf.co/cli/install.sh | bash -s
```

Authentication is optional for this public dataset but avoids low anonymous
rate limits:

```bash
hf auth login
```

## 2. AMI

AMI is the secondary lexical-filler check. The default command is a **dry
run** for the cleaner IHM test split; it reports the files and download sizes:

```bash
python scripts/00_download_ami.py
```

Download that split:

```bash
python scripts/00_download_ami.py --download
```

If AMI must replace VoxMM as the primary lexical-filler corpus, download all
IHM splits:

```bash
python scripts/00_download_ami.py \
  --splits train validation test \
  --download
```

The complete IHM configuration is approximately 15–16 GB as of November 2026.
Use `--config sdm` only for the optional distant-microphone check. Files are
stored in `data/raw/ami/`, and a `download_manifest.json` is written after a
successful transfer.

Do not use AMI's Kaldi `english.glm` to score fillers. Use the project's frozen
filler scorer.

## 3. VoxMM

VoxMM is the primary corpus. The current local drop location is
`data/raw/large-dataset/` (see the inventory doc). Keep archives private.
Metadata is CC BY 4.0; source-media copyright remains with the original owners.

If you are starting from a fresh machine without the local drop:

1. Request VoxMM from <https://mm.kaist.ac.kr/projects/voxmm/> using an
   institutional email.
2. Place the authorized v1.0.x archives under `data/raw/large-dataset/`.
3. Record hashes in the inventory before any Test inspection.

When using the prepare script with a single combined archive path:

```bash
python scripts/00_prepare_voxmm.py \
  --archive /path/to/authorized/VoxMM.zip
```

For the already-downloaded multi-file drop, keep the zips in
`data/raw/large-dataset/` until a controlled prepare/extract step is recorded.
Do not mass-extract the WAV archive into a git-tracked path.

The official archive does not contain media. The script reads only source URLs
present in the supplied metadata. After checking that your research use
complies with the source-video terms, download 16 kHz mono WAV files:

```bash
python scripts/00_prepare_voxmm.py \
  --download-audio \
  --acknowledge-source-rights
```

Test a small pilot first:

```bash
python scripts/00_prepare_voxmm.py \
  --download-audio \
  --acknowledge-source-rights \
  --limit 5
```

Outputs under the actual VoxMM dataset root:

- `wav/<video_id>.wav` — source audio used by the official preprocessor
- `download_report.csv` — URL, status, and failure reason for every video
- `data_audit.json` — metadata versions, status totals, and usable-audio rate

Rerunning is safe: existing non-empty WAV files are recorded and skipped.
Unavailable or removed videos remain in the report rather than being silently
ignored. Never redistribute downloaded source media.

## 4. Important project rules

- Do **not** download or use LRS-VoxMM; its disfluent utterances were removed.
- Do not inspect official VoxMM Test outputs until thresholds and the filler
  weight are frozen on validation.
- Keep all raw data out of version control.
- Record the exact AMI revision and retain the VoxMM audit reports.
