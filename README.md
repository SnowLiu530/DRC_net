# DRC-Net 

This repository provides the experimental evidence and public implementation package supporting the **DRC-Net**. 

## 1. Code and Training Entry Points

The paper implementation is `src/physical_mf_pipeline/stage1/`. It contains the recovered forward model, iterative reconstructor, strict checkpoint loader, and recovery validator for `physical_mf_best.pth`. Supporting modules for motion, PSF generation, NAFNet initialization, and dataset loading remain under `src/physical_mf_pipeline/`.

The recovered paper-era checkpoint is provided at `weights/physical_mf_best.pth`. It is loaded strictly by `src/physical_mf_pipeline/stage1/loader.py` and requires the frozen NAFNet initializer specified by the evaluation command.

## 2. Supplementary Experiments

### 2.1 Corrupted-frame Robustness

The aggregate stress protocol randomly corrupts observations. The black/white frame shown in the manuscript is only a visualization example and is not the aggregate test definition.

| Condition | PP-only / fixed phase | Full DRC-Net | Full gain |
| --- | ---: | ---: | ---: |
| Clean PSNR | 21.0823 | 21.0826 | +0.0003 |
| Stress PSNR | 20.5515 | 21.0878 | +0.5364 |
| Stress SSIM | 0.8188 | 0.8432 | +0.0244 |
| Stress Edge-F1 | 0.8586 | 0.8722 | +0.0136 |


### 2.2 Stage-wise Reconstruction Analysis

The existing unfolding diagnostic provides PSNR and mean reprojection error on 164 sequences:

| Stage | PSNR | Mean reprojection error |
| --- | ---: | ---: |
| X0 | 20.2756 | 0.04170 |
| X1 | 20.4145 | 0.04695 |
| X2 | 20.3719 | 0.05197 |
| X3 | 20.0235 | 0.06018 |
| X4 | 21.0826 | 0.03985 |

### 2.3 Impact of Shared-PSF Estimation on Reconstruction Performance

This supplementary experiment is conducted independently of Tables 1 and 3. Five LQ observations are generated from each HQ image using translations of `(-2,-1)`, `(-1,0)`, `(0,0)`, `(1,0)`, and `(2,1)` pixels and anisotropic Gaussian blur with base parameters $\sigma_\parallel=1.6$, $\sigma_\perp=1.0$, and $\theta=0$.

The parameter $v$ controls the difference in blur strength along the main axis across the five frames. When $v=0$, all five frames have the same blur. As $v$ increases, some frames become more blurred and others less blurred, while the average blur scale remains unchanged. All models are tested without retraining. For the GT shared PSF setting, we directly use the known PSF parameters instead of estimating them through SPE, while PCSE still estimates the motion between frames.

| Blur variation ($v$) | Method | PSNR ↑ | SSIM ↑ | Edge-F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 0.00 | konwn PSF | 22.5161 | 0.8574 | 0.8215 |
| 0.00 | Estimated shared PSF | 22.3989 | 0.8554 | 0.8171 |
| 0.25 | PP-only | 22.3560 | 0.8546 | 0.8156 |
| 0.25 | Full | 22.3624 | 0.8548 | 0.8163 |
| 0.50 | PP-only | 22.3096 | 0.8536 | 0.8155 |
| 0.50 | Full | 22.3201 | 0.8539 | 0.8162 |
| 0.75 | PP-only | 22.3417 | 0.8544 | 0.8173 |
| 0.75 | Full | 22.3457 | 0.8545 | 0.8178 |

The estimated shared PSF achieves reconstruction performance close to that of the GT shared PSF. Compared with PP-only, the full model consistently achieves modest improvements across different levels of inter-frame blur variation, demonstrating the contribution of dynamic reliability weighting under PSF mismatch.

### 2.4 Table: `TartanAviation Synthetic Sequences test results.`

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | Target-PSNR↑ | Target-SSIM↑ | HF-error↓ | Edge-F1↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NAFNet | 20.0536 | 0.8079 | 0.4368 | 14.0465 | 0.4441 | 0.055690 | 0.6210 |
| EDVR | 19.9981 | 0.7966 | 0.2732 | 19.2488 | 0.7989 | 0.015117 | 0.7213 |
| FMA-Net | 19.1654 | 0.7989 | 0.3044 | 12.2456 | 0.6293 | 0.025574 | 0.5748 |
| RVRT | 20.0828 | 0.6103 | 0.3527 | 18.3231 | 0.7746 | 0.016104 | 0.7249 |
| VD-Diff | 19.8514 | 0.7574 | 0.2179 | 18.3287 | 0.7678 | 0.018057 | 0.7476 |
| DSTNet+ | 20.2385 | 0.7775 | 0.2428 | 19.1097 | 0.7302 | 0.019512 | 0.7119 |
| ASTNet (2026) | 19.8525 | 0.7921 | 0.4166 | 19.8520 | 0.7911 | 0.014723 | 0.4491 |
| DRC-Net | **21.0594** | **0.8446** | **0.2133** | **21.0594** | **0.8371** | **0.014139** | **0.8624** |

### 2.5 Table: `Self-collected Dual-Camera sequence test results.`

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | Target-PSNR↑ | Target-SSIM↑ | HF-error↓ | Edge-F1↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NAFNet | 29.7385 | 0.9028 | 0.2300 | 29.4195 | 0.8788 | 0.2276 | 0.7161 |
| EDVR | 28.1894 | 0.8736 | 0.2807 | 27.6722 | 0.8415 | 0.3852 | 0.7404 |
| FMA-Net | 23.0852 | 0.8092 | 0.4823 | 22.1924 | 0.7249 | 0.5562 | 0.3538 |
| RVRT | 26.4771 | 0.8216 | 0.3156 | 25.3177 | 0.7683 | 0.4536 | 0.6521 |
| VD-Diff | 28.7201 | 0.8842 | 0.2661 | 28.0516 | 0.8567 | 0.3118 | 0.7035 |
| DSTNet+ | 30.0909 | 0.9004 | 0.2275 | 30.1938 | 0.8843 | 0.3031 | 0.7795 |
| ASTNet (2026) | 18.2554 | 0.6176 | 0.7785 | 18.6542 | 0.59236 | 0.7620 | 0.0058 |
| DRC-Net | **30.6698** | **0.9031** | **0.2135** | **30.3000** | **0.8887** | **0.2238** | **0.8003** |

## 3. Ablation Configurations

`PP` is the fixed phase prior, `DR` is stage-wise residual-based dynamic reliability, `FA` is reliability-weighted feature aggregation, and `DC` is reliability-weighted data consistency.

| Variant | PP | DR | FA | DC | Frame weights |
| --- | ---: | ---: | ---: | ---: | --- |
| Uniform weights | × | × | √ | √ | equal for all frames |
| PP-only | √ | × | √ | √ | fixed phase prior |
| FA-only | √ | √ | √ | × | dynamic, used in FA only |
| DC-only | √ | √ | × | √ | dynamic, used in DC only |
| Full DRC-Net | √ | √ | √ | √ | dynamic, used in both paths |

Uniform weighting retains the multi-frame FA/DC pipeline but cannot account for alignment quality or degradation mismatch. It can improve coarse structure while leaving local edge shifts and intensity bias; the fixed phase prior then further improves PSNR.


## 4. Dataset Construction, Acquisition, and Split

Every sample is a temporally ordered five-frame input sequence, \(\{I_t\}_{t=1}^{5}\), with the third frame as reference time. The centre-time HQ image \(X_{\rm GT}\) is the reconstruction target. Partitioning occurs at the source-trajectory or acquisition-sequence level **before** five-frame examples are generated. Consequently, neither overlapping frames nor adjacent temporal segments from a held-out sequence occur in training. Training, validation, and held-out test partitions are source-sequence-disjoint; the validation-sequence count is not enumerated here. Validation is performed every 500 iterations, and the highest-validation-PSNR checkpoint is retained. Test data are used only for final evaluation and never for training, checkpoint selection, or hyperparameter selection.

| Dataset | Training sequences | Held-out test sequences | Partition rule |
| --- | ---: | ---: | --- |
| TartanAviation | 856 | 164 | trajectory-disjoint |
| Self-collected dual-camera | 1,056 | 126 | acquisition-sequence-disjoint |

### 4.1 TartanAviation: Controlled Diffraction-and-Motion Synthesis

Target-centred crops are organised into five-frame sequences. The target height is approximately \(h_{\rm tar}=0.5H\), where \(H=256\) is the cropped-image height. For each sequence, we sample

$$
\eta_A \sim \operatorname{Unif}(0.35,0.65), \qquad
D_{\rm Airy}=\frac{h_{\rm tar}}{\eta_A}, \qquad
\rho_0=\frac{D_{\rm Airy}}{2}.
$$

Here \(D_{\rm Airy}\) is the simulated Airy-disk diameter and \(\rho_0\) is its first-zero radius. The circular-aperture Airy PSF \(h_A\) is sampled on the image grid and normalized to unit sum. For targets of approximately 128 pixels height, its first-dark-ring radius is about 98--183 pixels, representing the severe diffraction-limited regime addressed by the method.

For annotated target-centre displacement \(\Delta\mathbf c_t=(\Delta c_{x,t},\Delta c_{y,t})\), a unit-sum directional motion kernel \(h_{M,t}\) uses

$$
\phi_t=\operatorname{atan2}(\Delta c_{y,t},\Delta c_{x,t}),\qquad
\ell_t=\max\!\left\{1,\operatorname{round}\!\left(\beta\lVert\Delta\mathbf c_t\rVert_2\right)\right\},
\quad \beta\sim\operatorname{Unif}(0.3,0.7).
$$

The corresponding HQ frame is degraded as

$$
I^{\rm LQ}_t=\mathcal S\!\left(X^{\rm HQ}_t * h_A * h_{M,t}\right),
$$

where \(*\) denotes convolution and \(\mathcal S\) is the dataset preprocessing/sampling operation. Thus the sequence preserves annotated inter-frame motion while providing paired HQ supervision and known degradation factors. [The manifest-driven synthesis script](scripts/synthesize_tartanaviation.py) implements this protocol. Trajectory-level partitioning yields 856 training sequences and 164 held-out test sequences.

The input manifest for `synthesize_tartanaviation.py` contains `sequence_id`, `trajectory_id`, `split`, `frame_1`--`frame_5`, and target-centre coordinates `cx_1`, `cy_1`, ..., `cx_5`, `cy_5`, all in the corresponding HQ-frame coordinates. Source trajectories must be assigned to a partition before synthesis; the script preserves this partition and does not split trajectories itself.

Use `split_tartanaviation_by_trajectory.py` first to create this partitioned manifest. It assigns every sample from one `trajectory_id` to exactly one split, then preserves all other columns for subsequent synthesis:

```bash
python scripts/split_tartanaviation_by_trajectory.py \
  --input-manifest manifests/tartanaviation_raw_sequences.csv \
  --output-manifest manifests/tartanaviation_split_manifest.csv \
  --ratio 8 1 1 \
  --seed 42
```

```bash
python scripts/synthesize_tartanaviation.py \
  --manifest manifests/tartanaviation_split_manifest.csv \
  --data-root data/TartanAviation \
  --output-dir data/TartanAviation_LQ \
  --output-manifest manifests/tartanaviation_lq_manifest.csv \
  --seed 2026
```

### 4.2 Self-collected Synchronized Dual-Camera Sequences

The physical dataset uses a synchronized grayscale dual-camera system. Vertically mounted 5--10 mm aircraft models move on a programmable platform. At each time instant, the HQ channel records a reference observation and the restricted-aperture LQ channel records a diffraction-degraded observation; the channels share approximately the same viewing axis and field of view. Five consecutive LQ observations form the input and the centre-time HQ observation is the paired target.

The controlled 35 m acquisition distance equivalently reproduces diffraction-scale imaging in the experimental optical geometry. At \(\lambda=550\) nm, \(1.22\lambda L/D_{\rm LQ}\approx10\) mm matches the target scale. Checkerboard control points calibrate the two channels. LQ observations are brought to the HQ angular sampling scale using

$$
r_{\rm HL}=\frac{f_{\rm HQ}/p_{\rm HQ}}{f_{\rm LQ}/p_{\rm LQ}}=43.38,
$$

followed by local upsampled-DFT refinement for residual sub-pixel alignment. Here \(f\) and \(p\) are focal length and pixel pitch. These operations create a common coordinate system for paired evaluation; they do not restore LQ detail.

The physical-data workflow is: (1) synchronously record paired HQ/LQ frames; (2) calibrate the two cameras and group temporally consecutive observations into five-frame sequences; (3) assign each complete acquisition sequence to training, validation, or held-out testing before crop generation, augmentation, or resampling; and (4) preprocess only within its assigned partition.

The shared PSF is estimated on the resampled HQ grid. Let \(\widetilde I_t=\mathcal R_{\rm LQ\to HQ}(I_t^{\rm raw})\) denote the resampled and registered LQ observation. Since the reconstructed image \(X^{(k)}\) and \(\widetilde I_t\) share the same sampling grid, physical reprojection at stage \(k\) only requires applying the estimated inter-frame motion and shared PSF convolution:

\[
\widehat I_t^{(k)} = \mathcal H_{\widehat h}\left(\mathcal W_{\widehat m_t}(X^{(k)})\right),
\]

\[
r_t^{(k)} = \widetilde I_t - \widehat I_t^{(k)}.
\]

#### 4.2.1 Public Self-collected Example

Due to privacy policy, the complete self-collected dataset cannot be released at present; please stay tuned for the full dataset release.

### 4.3 Scope and Limitations

TartanAviation provides paired, controllable diffraction and frame-dependent motion; the dual-camera data provide synchronized physical observations with real sensor/optical effects under controlled geometry. Neither is presented as a full substitute for in-orbit long-range measurements. DRC-Net assumes shift-dominant motion and one sequence-shared **effective** PSF: its learned Gaussian kernel compactly represents dominant short-sequence blur, rather than recovering every physical Airy, motion, or sensor PSF. Spatially varying atmospheric turbulence, long-path atmospheric effects, nonrigid motion, and rapidly varying blur are not explicitly modelled.

## 5. Training Protocol

All methods are trained on the same dataset split without external restoration checkpoints. FMA-Net follows its original two-stage training strategy with pretrained RAFT for motion feature extraction.We have added ASTNet (2026), a recent spatiotemporal Transformer for video deblurring, to provide a more up-to-date comparison. ASTNet was evaluated using the same five-frame input, image resolution, and data splits as DRC-Net. The results are added to tables. DRC-Net uses a frozen NAFNet initializer trained on the same dataset split, with the remaining modules jointly optimized. 

DRC-Net is optimized with AdamW for 15,120 steps, batch size 4, constant learning rate `1e-5`, `betas=(0.9, 0.999)`, and unit gradient clipping. The final public configurations will state the five-frame convention, split-manifest placeholder, initialization/checkpoint policy, loss weights, number of unfolding stages, random seed, optimizer, and evaluation arguments. 

## 6. Random Seeds and Statistical Reporting

Table 1 uses the reproducible seed `2026`. Table 3 averages three runs with commonly used seeds `0`, `42`, and `3407`, and reports the corresponding mean and standard deviation where shown.




