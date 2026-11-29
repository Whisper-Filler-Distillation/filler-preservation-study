# VoxMM local inventory

Authorized VoxMM v1.0.0 materials currently live under the ignored path
`data/raw/large-dataset/`. Do not commit these archives. Do not redistribute
source media. Official VoxMM Test transcripts remain unread.

## Files on disk

| File | Role | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `vmm_metadata.zip` | Per-video JSON metadata and timed segments | 6,748,213 | `58db2ba9e8803b876ef728f6a5e4943dddd55473e19749e8420af52728786697` |
| `vmm_wav.zip` | 16 kHz mono WAV audio | 10,421,403,617 | `1e7f735c8a8731641b03ee881252cbd6f2eaca873877012dcb5addb1d84290c1` |
| `vmm_facetrack.zip` | Face-track JSON linked to segments | 317,820,096 | `ffdc3cf40b680e83967d47461df09ee8b029b67586cf063dd5c89e5c21da88b5` |
| `vmm_split.zip` | Official development and Test video-ID lists | 3,129 | `704e36d3623b7827548200375ce56637d1ae94fbb066518ba5eb1dbd79564dce` |
| `vmm_interjection_list.txt` | Full VoxMM interjection vocabulary | 233 | `e2eb7df2916499264b92628530daacd89a48a6cb08571421f446918dd0560fbd` |

## Split counts

- Development video IDs in `split/train.txt`: **247**
- Official Test video IDs in `split/test.txt`: **42** (IDs counted only)
- Overlap between development and Test ID lists: **0**
- Metadata JSON files inside `vmm_metadata.zip`: **289**
- WAV files inside `vmm_wav.zip`: **289**
- Entries in the interjection list: **50**

Audio format check on the WAV archive: **16 kHz, mono, 16-bit** for sampled
files; total source-audio duration about **109.3 hours**.

## Working rules for this drop location

1. Treat `data/raw/large-dataset/` as the current authorized VoxMM drop folder.
2. Keep archives zipped until a controlled prepare/extract step is recorded.
3. Never inspect official Test transcript content until thresholds and beta are
   frozen on validation.
4. Use [LABELING_SCHEME.md](LABELING_SCHEME.md) for annotation interpretation.
5. The interactive website browser embeds a **balanced Dev-only sample**, not
   the full corpus. See `project-introduction.html#dataset` and
   `scripts/build_voxmm_dev_samples.py`.

## Not yet done

- Controlled prepare/extract into a stable working tree
- Five-video usable-audio pilot and full usable-video audit
- Frozen video-level train/validation split manifests from development IDs
- Content and verbatim reference generation

## Usable-audio audit (development only)

Evidence: `data/processed/voxmm/full_audit/data_audit.json`

- Development videos requested: **247**
- Usable (`ok`): **247**
- Usable-video rate: **1.0**
- Development audio duration decoded from WAVs: about **101.6 hours**
- Official Test IDs counted only: **42**
- Official Test transcripts inspected: **no**
- Failed list: empty

Re-run with:

```bash
python scripts/00_audit_local_voxmm_wavs.py
```
