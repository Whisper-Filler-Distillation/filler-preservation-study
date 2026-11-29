# Whisper filler-distillation final audit gates

- VoxMM split is video-level with no train/validation/Test overlap.
- Official Test was used once after validation choices were frozen.
- Content and verbatim references come from the same segments.
- Frozen filler scorer never uses Whisper normalization for filler metrics.
- Teacher met the 50% validation filler-recall gate or fallback is documented.
- R1/R2 retained-ID hashes match.
- Filter comparisons record and, when needed, match retained hours.
- R4 includes insertion rates.
- Cluster bootstrap uses video/meeting units.
- Human ratings are blind and keep faithfulness/readability separate.
- Model revisions, Distil-Whisper commit, LoRA config, thresholds, beta, seeds,
  environment, and retained lists are published where licensing permits.
- Claims cite closest work and avoid forbidden novelty language.
