# Data download guide

Run all commands from the repository root.

## Current workspace status

- **Downloaded:** AMI IHM `test` split, 4 Parquet shards, about 1.3 GB.
- **Pending:** authorized VoxMM v1.0.x metadata archive and source-audio audit.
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

VoxMM is the primary corpus, but access cannot be automated:

1. Request VoxMM from <https://mm.kaist.ac.kr/projects/voxmm/> using an
   institutional email.
2. Download the authorized v1.0.x metadata archive.
3. Keep the archive private. Metadata is CC BY 4.0, while source-media
   copyright remains with the original owners.

Extract and audit the archive without downloading source media:

```bash
python scripts/00_prepare_voxmm.py \
  --archive /path/to/authorized/VoxMM.zip
```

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
