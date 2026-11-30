# AST + VBx Speaker Diarization

This is the code from my Thesis "Speaker Diarization with Audio Spectrogram Transformers"

Speaker diarization pipeline that uses the [Audio Spectrogram Transformer (AST)](https://github.com/YuanGongND/ast) as a speaker-embedding extractor and **VBx** (Variational Bayes HMM) for clustering and resegmentation. It includes a benchmark on the [VoxConverse](https://github.com/joonson/voxconverse) dataset, scored with Diarization Error Rate (DER).

Everything lives in one notebook: `AST_VBx_Diarization_v2.ipynb` (written for Google Colab).

## Pipeline

```
Audio
  ↓  load_fbank()              full-audio log-Mel fbank (T × 128)
  ↓  Silero VAD                speech-only segments
  ↓  Sliding windows           1.5 s windows, 0.5 s hop (speech only)
  ↓  AST encoder (no CLS)      patch embeddings (N_real_patches × 768)
  ↓  Masked mean-pool          only real (non-padded) patches
  ↓  L2 normalisation          unit-sphere embeddings (N_windows × 768)
  ↓  Speaker count estimation  GMM + BIC on PCA-reduced embeddings
  ↓  VBx (VB-HMM)              γ posteriors (N_windows × S)
  ↓  Speaker labels / RTTM     timeline + posterior plot
```

### Key design choices

- **Patch embeddings, not CLS.** Patch tokens (positions `[2:]`) are used instead of the AudioSet-tagging CLS token.
- **Padding-aware pooling.** Windows are zero-padded to 1024 frames, and only real patches go into the mean-pool (`real_patch_indices()`). For a 1.5 s window that is 14 × 12 = 168 of 1212 patches, so padding doesn't bias the embedding.
- **VAD first.** Silero VAD removes silence before windowing, which prevents false-alarm inflation. It needs no HuggingFace token.
- **VBx.** A VB-HMM with cosine-similarity emissions scaled by `Fb` and first-order Markov transition probability `Fa`.

## Usage

1. Open `AST_VBx_Diarization_v2.ipynb` in Google Colab (a GPU runtime is recommended).
2. Run the cells in order. They install dependencies, clone the AST repo (for `src/models.py`), download the AudioSet checkpoint, and load Silero VAD.
3. In section 8, set `AUDIO_URL` / `AUDIO_PATH` for your own file and run the demo. It produces:
   - a diarization timeline, a posterior plot and a PCA plot of the embeddings,
   - `diarization.rttm` (standard RTTM output).
4. Section 9 benchmarks on VoxConverse. With `DEMO_MODE = True` it downloads the dev set (~400 MB). Set `MAX_FILES = None` to evaluate every file. The metric is DER with a 0.25 s collar and overlaps included.

### Main dependencies

`torch`, `torchaudio`, `timm==0.4.5`, `librosa`, `scikit-learn`, `scipy`, `numpy`, `pyannote.core`, `pyannote.metrics`, `matplotlib`, `pandas`

## Hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `window_sec` | 1.5 | Longer gives smoother embeddings but less temporal precision |
| `hop_sec` | 0.5 | Smaller gives finer resolution but is slower |
| `Fa` | 0.1 | Higher gives fewer speaker turns; lower gives more switching |
| `Fb` | 17.0 | Higher gives sharper posteriors; too high and VBx won't move |
| `max_speakers` | 8 | Hard cap on estimated speaker count |
| `min_speakers` | 1 | Floor for estimated speaker count |
| `vad_threshold` | 0.5 | Lower picks up more speech |
| `vad_min_dur` | 0.5 s | Drops VAD segments shorter than this |
| `max_iters` | 40 | VBx iteration cap (usually converges in under 20) |

## Evaluation

DER = (Missed Speech + False Alarm + Speaker Confusion) / Total Reference Speech

The benchmark reports per-file and corpus-level DER, with a breakdown into MS / FA / SC.

## Credits

- [AST: Audio Spectrogram Transformer](https://github.com/YuanGongND/ast), Yuan Gong et al.
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [VoxConverse](https://github.com/joonson/voxconverse)
- [pyannote.metrics](https://github.com/pyannote/pyannote-metrics)
