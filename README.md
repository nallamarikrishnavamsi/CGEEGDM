# CGEEGDM: Connectivity-Guided EEG Diffusion Model

Graph-conditioned classification of EEG windows from the Kaggle HMS (Harmful Brain Activity) dataset. The model starts from a pretrained EEG diffusion model (EEGDM) and adds a channel-wise graph branch built from imaginary coherence (iCOH) between EEG channels. The graph branch modulates the EEGDM tokens with FiLM.

## Method

1. A 10-second window of 20 bipolar EEG channels passes through the frozen EEGDM backbone, which has 20 S4D layers. The gate activations of each layer are pooled over 1-second windows, giving tokens of shape (layers, pools, channels, 128).
2. For each window, iCOH is computed with Welch's method (2-second segments, 50% overlap, 0.5 to 75 Hz). The result is a 20 x 20 symmetric adjacency matrix.
3. A three-layer residual graph convolutional network runs over the adjacency matrix and gives one embedding per channel.
4. FiLM uses each channel's graph embedding to compute a scale and a shift for that channel's tokens. Both are zero-initialised, so at the start of training the tokens pass through unchanged.
5. A Latent Fusion Transformer and a transformer encoder classify the conditioned tokens. The model is trained with KL divergence against the expert vote distribution.

Only the graph branch, FiLM, the fusion layers, the encoder and the classifier are trained. The backbone stays frozen.

## Repository layout

### model/

| File | Purpose |
|---|---|
| `diffusion_model.py`, `s4standalone.py`, `util.py` | EEGDM denoiser and S4D layers (backbone) |
| `diffusion_model_pl.py` | Lightning wrapper for the diffusion model |
| `classifier.py` | EEGDM classifier head |
| `extractor_foldfix.py`, `extractor_nofold.py` | Latent token extraction from the backbone |
| `graph_utils.py` | Builds the adjacency matrix from the iCOH vector |
| `graph_encoder.py` | Graph encoder used by the baseline classifier |
| `graph_encoder_channelwise.py` | Channel-wise graph encoder used by CGEEGDM |
| `graph_film.py` | FiLM modulation |
| `graph_conditioned_classifier.py` | Graph-conditioned classifier used by the baseline fine-tuning script |
| `graph_conditioned_classifier_channelwise.py` | CGEEGDM model |
| `extensions/kernels/` | Optional CUDA kernels for the S4 layers |

### src/

| File | Purpose |
|---|---|
| `icoh.py`, `bipolar.py` | iCOH computation and the bipolar channel ordering |
| `precompute_icoh.py` | Caches iCOH vectors for every window |
| `precompute_signal_cache.py` | Caches the preprocessed EEG signals |
| `finetune_graphcond.py` | Baseline fine-tuning |
| `finetune_graphcond_channelwise.py` | CGEEGDM fine-tuning |
| `evaluate_per_class_v3.py` | Test metrics, per-class results and confusion matrices |
| `util.py` | Early stopping and helper functions |

### Other folders

- `dataloader/ConnectivityTUEVDataset.py`: returns the EEG signal, the soft label and the iCOH vector for each window.
- `run_*.sh`: SLURM job scripts for the seed 42 runs.
- `figures/`: per-class results and confusion matrices for the seed 42 runs.

## Running

The pipeline needs an EEGDM backbone checkpoint at `checkpoints/backbone.ckpt`. The checkpoint is not included in this repository.

The scripts were written for SLURM on a shared server. Before use, change the paths in the `#SBATCH` lines and the `--data_root` argument to match your setup.

Suggested order:

1. `run_precompute_icoh.sh`, then `run_precompute_signal_cache.sh`
2. Cross-patient training: `run_baseline_finetune_orig_seed42.sh` and `run_graphcond_channelwise_icoh_noalign_orig_seed42.sh`
3. Intra-patient training: `run_baseline_finetune_intra_seed42.sh` and `run_graphcond_channelwise_icoh_noalign_intra_seed42.sh`
4. Evaluation: the `run_eval_*.sh` scripts

Run names keep the label "noalign" from the experiments. The alignment loss is no longer in the code.

## Results (seed 42)

| Setting | Model | Cohen's κ | Balanced accuracy | Weighted F1 |
|---|---|---|---|---|
| Cross-patient | EEGDM | 0.5399 | 0.6182 | 0.6167 |
| Cross-patient | CGEEGDM | 0.5494 | 0.6273 | 0.6258 |
| Intra-patient | EEGDM | 0.5758 | 0.6438 | 0.6465 |
| Intra-patient | CGEEGDM | 0.6229 | 0.6866 | 0.6904 |

Cross-patient evaluation uses test patients who do not appear in training. Intra-patient evaluation splits the data by recording, so test patients also appear in training.

These results come from a single seed (42).
