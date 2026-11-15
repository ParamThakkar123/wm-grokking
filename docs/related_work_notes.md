# Related-work notes: "Do World Models Grok Physics?" (ICWM 2027)

Compiled 2026-11-11 from alphaXiv. **Reading status:**

| id | how it was read |
|---|---|
| 2603.21546 | full text (complete) |
| 2608.30692 | full text incl. all appendices (complete) |
| 2609.10657 | full text incl. appendices (complete) |
| 2610.00251 | full text incl. all appendices (complete) |
| 2609.39604 | about 15 of 35 pages (intro, Secs. 2-4, App. A, B.1, E, F, Fig. 12), retrieved through targeted PDF queries |
| 2606.23587 | essentially complete (8 pages) |
| everything else in Sec. 5 | **search-result abstract snippets only, not read** |

Heads-up: two of the four assigned ids are not grokking or world-model-RL papers. 2608.30692 is about state tracking in video world models. 2610.00251 is about statistical tests for memorization in image generative models. Their relevance to us is indirect (see below).

---

## 1. arXiv 2603.21546

**Title:** What Do World Models Learn in RL? Probing Latent Representations in Learned Environment Simulators
**Authors:** Xinyu Zhang (Anyscale), sole author. **Year:** 2026 (v1 23 Mar 2026). ICLR 2026 2nd Workshop on World Models, 5 pages.

**Setting / method.** Interpretability of two pretrained world models: IRIS (VQ-VAE with 16 tokens and codebook 512, plus a 10-layer GPT-2 transformer) and DIAMOND (UNet diffusion). Both are trained on Atari Breakout and Pong. Frozen activations come from 10,000 frames per game, and ground truth comes from Atari RAM (ball x/y, paddle, score). The methods are:
- Ridge and 2-layer MLP probes per layer, scored by 5-fold CV R². The selectivity gap is Δ = R²_MLP − R²_lin.
- Controls: random model, shuffled labels, raw pixels.
- Causal intervention: h' = h + α·ŵ along the probe direction, measuring KL and token change rate.
- Analysis of the 40 IRIS attention heads, and token ablation (zero, mean or random replacement).

**Main findings.**
- IRIS on Breakout, linear probes: ball-x R² = 0.85 ± 0.006 (MLP 0.91). Ball-y R² is only 0.58. Paddle and score R² > 0.99.
- The VQ-VAE encoder alone already gives ball-x R² = 0.83. The transformer adds only about +0.02, and the probe profile is flat across layers.
- DIAMOND shows an inverted V. Early encoder layers have negative R² (down to −1.45). The bottleneck peaks at 0.81, and decoder layers are nonlinear (MLP 0.91 vs linear −0.27 at dec 2).
- Pong is easier: R² ≥ 0.95 for both models, with Δ ≤ 0.03.
- Causal interventions give a correlation between |α| and KL of about 0.96–0.98. Player-x interventions give about 16× larger KL than ball interventions.
- Token ablation rankings agree across baselines (ρ > 0.92). Token 0 (score/brick region) matters most.
- Minor inconsistency in the paper: the text says r = 0.97 for all three properties, the Fig. 2 legend says 0.98/0.98/0.96, and the contributions list says r > 0.95.

**Relation to us.**
- Same family of tools: linear probes on world-model internals, and IRIS as a validation model.
- Different question. They probe a single converged checkpoint for *state* variables (positions, score). They do not study training dynamics, the memorise-then-generalise transition, or the transition *rule*, and they report no held-out-configuration or planning evaluation.
- Atari is not an exact-rule environment, so they have no ground-truth rule to test against.

**Cite for:**
- Prior evidence that world models such as IRIS and DIAMOND carry linearly decodable state.
- Precedent and protocol for linear probes on IRIS layers, including the random-model, shuffled-label and raw-pixel controls. We should adopt these controls.
- The observation that in IRIS the tokenizer does most of the spatial encoding. This matters for where we probe IRIS: probes on the tokenizer may look "generalised" regardless of whether the dynamics model has grokked.

**Novelty threat:** none. It contains no training-time analysis, no grokking and no memorisation.

---

## 2. arXiv 2608.30692

**Title:** Can Video World Models Track Unobserved World States?
**Authors:** Joonghyuk Shin, Yicong Hong, Jaesik Park, Xun Huang (Seoul National University; Roblox). **Year:** 2026 (v2 28 Sep 2026). Preprint.

**Setting / method.**
- The core task is an action-conditioned video "Shell Game" with 5 cups, a visual analogue of the swap-only S5 word problem (NC¹-complete). The ball is visible only at the start and at the final reveal, and there is one swap per autoregressive chunk of 5 latent frames.
- Models are about 200M-parameter Wan-style latent DiTs trained from scratch with a frozen Wan VAE, using diffusion forcing and flow matching.
- Training: 30,000 five-swap episodes, 200K steps, NorMuon optimiser. Evaluation: chain lengths N = 5 to 30, scoring final ball-position accuracy (chance 0.2) plus PSNR, SSIM and LPIPS.
- Backbones compared: bidirectional and causal DiT, sliding-window attention (SWA1–7), RNN/GRU/LSTM, Mamba2, GDN, KDA, GDN2, GDP3 (each with and without negative eigenvalues), LaCT TTT fast weights, and scratchpad tokens.
- There is also a pixel-free S3/S5 toy depth sweep, plus Memory Maze (including rebuilt deterministic variants) and 3D Block World.

**Main findings.**
- **Standard backbones fit the training length without learning the rule.** All full-context attention and recurrent variants (except SWA1 baselines) reach 100% accuracy at N = 5 but fall toward chance beyond it, while PSNR stays high.
  - Visual fidelity does not imply state accuracy.
  - Going from 4 to 50 denoising steps does not help.
- **The KV cache is an append-only visual history.** SWA1–4 fail even at N = 5. SWA5 and wider windows fit N = 5 but fail at N = 10.
- **Probes on hidden state.**
  - Probes on the current readout decode the swap action at 1.0 accuracy, but the hidden ball position only near chance.
  - Fixed-bank probes on the carried state (B = 16) give ball accuracy at N = 5/10 of 0.87/0.78 for LaCT8 and 0.70/0.46 for GDN-neg. This is higher than the other backbones.
- **Negative eigenvalues help linear attention.** GDN-neg reaches 0.95 at N = 30.
- **LaCT8 fast weights extrapolate.** Accuracy at N = 5/10/20/30 is 1.00/1.00/0.98/0.69. The ablations show what matters:
  - A 1-layer MLP inner model fails (0.23 at N = 10).
  - Freezing W0 and W2 fails (0.14).
  - Freezing only W1 is fine (0.97 at N = 20).
  - An MSE inner loss fails even at N = 5 (0.22).
  - More heads help (H ≥ 4) even though each head's state is smaller.
- **Scratchpad tokens** generalise to N = 10 but reach chance by N = 20 because the memory norm explodes.
- **Pixel-free toy:** the Transformer's required depth grows with sequence length, even for S3.
- **Expressive does not mean learnable.** GRU and LSTM, which solve toy S5 in one layer, get only 1.00/0.30 and 1.00/0.17 at N = 5/10 inside the video stack.
- **Other environments:**
  - In Memory Maze with local-action conditioning, LaCT8 closes the gap to global-pose conditioning (SSIM 0.952 vs 0.952 at 800F, no collisions).
  - Negative eigenvalues give no consistent gain there.
  - In Block World, widening Mamba2's attention window from SWA1 to SWA10 lifts 320-frame PSNR from 21.32 to 32.29.

**Relation to us.**
- Same core theme: a world model can fit its training distribution perfectly yet not have learned the transition rule, and pixel or visual metrics hide this.
- Their "fit N = 5 but fail N = 10" is a length-generalisation shortcut. It is the sequence analogue of our "memorised training trajectories vs learned local rule".
- Differences:
  - They evaluate only the end of training (200K-step EMA). They never track when or whether rule-learning emerges, so there is no grokking analysis.
  - They state explicitly that memorisation is "impossible" in their setup (5×10^N episodes) and use length extrapolation instead.
  - They study architecture expressivity (TC⁰ vs NC¹), not optimisation dynamics, weight decay or dataset size.
  - No planning.
- Their hidden state is non-local and global (a permutation). Our GoL and push-world rules are local and fully observed.

**Cite for:**
- Visual fidelity ≠ rule or state correctness in action-conditioned world models.
- In-distribution accuracy says nothing about rule learning, which motivates our held-out-configuration rule accuracy and replay probe.
- Architecture as a confound: causal Transformer vs recurrent vs fast-weight backbones.
- Probing carried state vs readouts, as a methodological precedent for our linear probes.

**Novelty threat:** low. It is adjacent but does not look at training-time dynamics. One caution: a reviewer could argue that our transformer-vs-CNN gap reflects expressivity or depth limits rather than grokking dynamics. Our GoL and Sokoban rules are local, single-step and TC⁰, so we should say this explicitly.

---

## 3. arXiv 2609.10657

**Title:** Quantifying the Memorization-to-Generalization Transition: Scaling Laws and Phase Structure in Grokking
**Authors:** Anish Kataria (Princeton), sole author. **Year:** 2026 (v1 9 Sep 2026). The header says ICML 2026 (PMLR 306).

**Setting / method.**
- Two-hidden-layer MLPs with learned embeddings, width H ∈ {128, 256, 512}, on addition mod 113 and division mod 97.
- Sweep: data fraction D ∈ {0.3, 0.5, 0.7, 0.97}, learning rate η ∈ {0.001, 0.003, 0.01, 0.03}, weight decay λ ∈ {0.1, 0.3, 1.0, 3.0}. That is 384 configurations, **one seed each**.
- AdamW, full batch, up to 150K steps.
- Definitions: T_mem is the first step with train accuracy > 99%, and T_grok the first step with test accuracy > 95%.
- 356 runs completed (28 diverged) and 297 grokked (83.4%).
- They fit a log-linear power law for T_grok, plus a Weibull AFT survival model, and track weight norms in 20 runs.

**Main findings.**
- The fitted law is T_grok ∝ H^−0.27 · D^−2.04 · η^−0.50 · λ^−0.64, with R² = 0.732.
  - Adding interactions raises R² to 0.821 (leave-one-run-out 0.799).
  - Exponent standard errors: D ±0.12, λ ±0.05, H ±0.10.
- **Data dominates capacity.** Doubling D gives about 4.1× faster grokking, while doubling H gives only about 1.2×. Spearman ρ with T_grok is −0.52 for λ and −0.08 for H.
- **Significant interactions:** D×η +0.50, H×η +0.35, D×λ +0.38 (data partly substitutes for weight decay), H×λ −0.23.
- **Phase boundary at λ ≳ 1.0.** Fewer than 60% of runs grok at λ = 0.1, versus about 100% at λ ≥ 1, and the transition happens within about 3× in λ. The grokking gap ΔT spans 100 to over 100K steps and falls by more than 10× from λ = 0.1 to 3.0.
- **Weight norm.** In all 14 of 14 runs with a nontrivial gap, the norm at T_grok is lower than at T_mem (median ratio 0.42, IQR 0.31–0.54). The absolute norm at T_mem does not predict T_grok (ρ = 0.06), but the compression rate does.
- **Robustness:**
  - The D exponent holds across tasks (−1.95 for addition, −2.12 for division) and thresholds (−2.15 at 85% to −1.88 at 99%).
  - Seed CV is 8% median and up to 18% near the boundary.
  - The Weibull model has concordance 0.71 and shape k = 1.4.
- The appendix predicts that wider models form higher-effective-rank memorisation solutions at T_mem. This is directly testable with our effective-rank metric.
- **Weaknesses to note if citing:**
  - Single seed per configuration, and only 3 width levels.
  - The text says ρ = 0.06 (p = 0.83) for norm at T_mem vs T_grok, but the Fig. 7c legend says ρ = 0.63 (p = 0.003). This is an internal inconsistency.
  - Fig. 2's FLOPs fit shows "R² = nan", and the per-width T_grok-vs-FLOPs R² = 1.000 is tautological.
  - The paper claims to be the "first quantitative scaling law" for grokking. Treat that claim cautiously; the search turned up other 2026 grokking scaling papers (see Sec. 5).

**Relation to us.**
- This is the closest *grokking* reference for our "what controls the delay" question: dataset size, weight decay, model size, and weight norm as a regime indicator.
- Differences:
  - Their task is modular arithmetic with an MLP classifier. Ours is action-conditioned next-state prediction in grid environments with transformer vs CNN.
  - We add data *diversity* as a factor (distinct from size), a replay probe for memorisation, rollout and planning consequences, and validation on IRIS and DreamerV3.
  - They do not vary architecture family.

**Cite for:**
- Grokking background, the T_mem/T_grok definitions (consider aligning ours so results are comparable), and the claim that data fraction dominates width.
- The weight-decay phase boundary and norm compression (median ratio 0.42).
- A methodological template for regressing the delay on hyperparameters, including survival analysis for runs that never grok, which our runs will also have.
- A concrete, testable cross-domain prediction: does D dominate H in world models too?

**Novelty threat:** none for "grokking in world models", since its domain is modular arithmetic. It does pre-empt any claim that we are first to show data size dominating model size, a sharp weight-decay threshold, or norm compression during grokking. Frame these as *replications in a new domain*, not discoveries.

---

## 4. arXiv 2610.00251

**Title:** The Null Is the Hard Part: Exact Tests for Memorization in Generative Models
**Authors:** Sushovan Majhi, Pramita Bagchi (George Washington University). **Year:** 2026 (v1 23 Sep 2026). Preprint.

**Setting / method.** Statistical inference for memorisation audits of image generative models.
- **Model-level test.** They propose a swap (permutation) test: relabel the pooled training and held-out real images. It is exact for any statistic when the held-out set is a random split. They show that the established data-copying test (Meehan et al. 2020) is miscalibrated.
- **Image-level test.** They use a conformal outlier test against matched control captions, with Benjamini–Hochberg or Storey FDR control.
- **Recommended statistic.** A scale-restricted one: the small-scale mass of the Intersection Euler Characteristic Profile. A thresholded nearest-neighbour count at the near-duplicate scale r0 does equally well on specificity.
- **Testbeds:**
  - 3.9M-parameter DDPMs on CIFAR-10 subsets of 100 to 50,000 images, plus VAEs and GANs, for 29 generators in total.
  - Stable Diffusion v1.4, v1.5, RealisticVision 5.1 and SD2 on MemBench.

**Main findings.**
- **Memorisation vs training-set size (DDPM, 100K steps).**
  - 100 images: 483 of 500 samples are copies.
  - 200 images: 401 of 500.
  - 500 images: 103 of 500.
  - 1,000 images: 2 copies, so memorisation stops.
  - 1,000 images trained 3× longer (300K steps): 24 copies of 21 images, p = 0.055.
- **The data-copying Z_U against its normal reference** flags 10 of 24 non-reproducing generators. A model that never sees its training set gets Z_U = −9.8 while the swap test gives p = 0.91.
- **Under the swap null:**
  - Nearest-neighbour fraction rejects on 7 of 24 non-reproducers (overfitting, not copying).
  - Scale-restricted count rejects on 0 of 24 (McNemar p = 0.016).
  - All 4 reproducers are detected.
- **Power:** with 10 injected copies among 500 samples, the scale-restricted statistics catch them in every replicate, while the NN fraction needs 50 copies.
- **Image-level failure modes:**
  - Naive ranking gives 596 false discoveries among 2,365 controls ("semantic leakage").
  - Resampling makes the null 3× too narrow ("false concentration").
- **Correctly calibrated SD v1.4 audit:** 36 of 61 MemBench images certified (Storey: 44; calibrated maximum: 46.3). Held-out controls are falsely certified in 0.01% of splits.
- **Mitigations** that "halve" memorisation by the benchmark rule remove 2/3 to all of the certified images (11, 10, 6, 0 and 0 of 36 remain).
- **Shared memorisation:** two seeds trained on the same 200 images share 109 copied images vs 83 expected (p = 2×10⁻¹⁵).

**Relation to us.**
- Not about world models, grokking or dynamics.
- Relevant as **methodology for our replay probe**. Our "copy rate" is a memorisation statistic read against an implicit threshold, which is exactly what this paper criticises.
- Its lessons transfer directly:
  1. A memorisation statistic needs an explicit null. For the replay probe, a natural one is the copy rate of a model that has the true rule, or of a model never trained on that trajectory. A rule-following model can match the "memorised continuation" by chance whenever the switched action happens to give the same next state.
  2. Separate "overfitting toward the training distribution" from "reproducing specific training items". In our setting that is preferring frequent configurations vs replaying a specific trajectory.
  3. Report error rates and seeds, not thresholded counts.
- It also gives a concrete image-model fact for intuition: memorisation vanishes sharply between 500 and 1,000 training images at a fixed budget, and longer training re-introduces some copying.

**Cite for:**
- Calibrating our copy-rate / replay-probe metric against a proper null (permutation or relabelling of held-out vs training trajectories).
- The distinction between memorisation (copying specific items) and overfitting.
- Background that diffusion-based generative models memorise at small data. Possibly relevant to DIAMOND-style diffusion world models.

**Novelty threat:** none.

---

## 5. Extra alphaXiv searches

Three discovery searches were run:
1. "grokking" + "world model" (delayed generalisation in world and dynamics models).
2. "grokking" + "cellular automata" + "Game of Life".
3. "memorization" + "world model" + "transition rules" + "planning".

Papers I read (partially or fully) are marked **[read]**. All others are judged from the search-result snippet only and should be read before citing.

### Directly relevant: read

- **2609.39604 [read; about 15 of 35 pages].** *Why Do Conventional World Models Fail to Learn Cellular Automata?* by Shaoyang Guo and Ziming Liu (Meta Circle / PKU / Tsinghua), 2026. **This is the closest paper to ours.**
  - **Setup:** outer-totalistic CAs including Game of Life on an 8×8 torus. Models observe 8 frames and roll out 8. They compare CNN, raster transformer and diffusion world models. The metric is strict sequence (rollout) accuracy vs pixel accuracy.
  - **Pixel vs rollout gap:** the standard CNN gets 96.3% of pixels right but only 18.9% of rollouts on held-out rules, and joint diffusion completes 0%.
  - **Fixes:** 2D RoPE (39.1% → 100% on GoL), previous-frame 3×3 binding (25.8% → 99.9%) and causal freezing (42.2% → 99.9%).
  - **Training dynamics:** standard transformers "leave the marginal predictor within the first 18k steps or never"; 200K steps and a halved learning rate free no stuck run. Runs that escape show L2 (seen rules) tracking L3 (unseen rules), i.e. they "infer rather than recall".
  - **Must cite** for:
    - Pixel vs rollout accuracy, which overlaps our rollout-accuracy motivation.
    - Transformer vs CNN differences on GoL.
    - The abrupt-escape training dynamics.
  - **Differences:**
    - They use effectively unlimited, freshly generated trajectories, so there is no finite training set to memorise.
    - Their task is in-context rule inference across 2^18 rules, while ours is learning one fixed rule in the weights.
    - No weight decay or dataset-size study, no delayed generalisation after fitting the training data, no planning, no IRIS or DreamerV3.
  - What I did not read: whether the unread pages contain any grokking discussion; the queried sections and references contain none.
- **2606.23587 [read].** *It's Much Easier for Neural Networks to learn Game of Life Dynamics with the Right Activation Function: Polynomial KANs* by Tashin Ahmed and Q. Tyrell Davis, ALIFE 2026.
  - Single-step GoL on a 32×32 torus with minimal conv nets.
  - Success rates: ReLU 0/16, PolyKAN 128/128 (34 parameters), PReLU 124/128.
  - Builds on Springer & Kenyon (2021), "It's hard for neural networks to learn the Game of Life": 3 of 64 minimal ReLU runs succeed.
  - No grokking, memorisation or dataset-size analysis; it uses a continuous data stream.
  - Cite for: GoL learnability depends on inductive bias and initialisation (a lottery-ticket framing), which is relevant to our CNN arm.

### Grokking dynamics and metrics (snippets only)

- **2610.35112.** *Subspace Crystallization in Grokking: Rank Compression Tracks the Phase Transition* (Lossfunk, Oct 2026). Rank compression tracks grokking. This **pre-empts effective rank as a novel grokking indicator**, so cite it and position our effective-rank curves as applying a known indicator.
- **2606.13753.** *The Weight Norm Sets the Grokking Timescale: A Causal Delay Law* (Jun 2026). A causal weight-norm/delay relationship; relevant to our weight-norm metric.
- **2606.30388.** *A Stochastic–Geometric Theory of Scaling Laws in Grokking* (Mila et al., Jun 2026). Another grokking scaling-law paper, so 2609.10657's "first scaling law" claim is doubtful.
- **2609.26679.** *A Spectral Theory of Grokking: Weight Decay induces Feature Learning* (LMU / Stanford / Cambridge, Sep 2026). Weight decay drives an NTK-to-feature-learning transition. This is theory for our weight-decay knob.
- **2607.11666.** *How to Tame Grokking: Representation Geometry as a Control Signal* (Jul 2026). Representation geometry as a predictor and control of grokking.
- **2601.19791.** *To Grok Grokking: Provable Grokking in Ridge Regression* (Jan 2026). Provable grokking in a linear setting.
- **2606.00230.** *A Pre-Training Analogue of Grokking in Language Models* (UMass Lowell, May 2026). Grokking-like delayed generalisation under single-pass next-token prediction. This is relevant because our world models are also next-step predictors.
- **2609.17571.** *Where Grokking Happens: Distributed Utility and Fourier Recoding Without a Module Switch* (Zhejiang, 2026). Localising the memorisation-to-generalisation change inside a Transformer.

### World models, rules and planning (snippets only)

- **2610.37588.** *Understanding the limits of latent world models* (Helmholtz Munich / MCML, Oct 2026). Evaluates what latent world models actually capture beyond task performance.
- **2610.26811.** *State World Models: Execute the Rules, Generate the Pixels* (Tsinghua / GigaAI, Oct 2026). Separates exact rule execution from pixel generation.
- **2610.26844.** *AnyGoal: On World Model Generalization Beyond Expert Rollouts* (Brown / Mila / NYU, Oct 2026). World-model generalisation off the training-trajectory distribution, for planning. Relevant to our replay-probe and planning claims.
- **2609.33030.** *What Must a World Model Distinguish for Planning?* (Georgia Tech / UIUC, Sep 2026). Prediction accuracy vs planning sufficiency.
- **2609.32322.** *Not All Errors Matter: Decision-Relevant Prediction Error Predicts Planning Quality* (Sep 2026). Relevant to "planning works only after grokking".
- **2508.16745.** *Beyond Memorization: Extending Reasoning Depth with Recurrence, Memory and Test-Time Compute Scaling* (MBZUAI et al., 2025). Rule learning vs memorisation on 1D cellular automata.
- **2410.02536.** *Intelligence at the Edge of Chaos* (Yale et al., 2024). Training on elementary-CA rules of differing complexity.

---

## Novelty assessment (honest)

1. **"No prior paper on grokking in world models."** Among everything I read and the three searches I ran, I found no paper that shows or studies grokking (memorise, then later generalise to the rule) in an action-conditioned world model. None of the four assigned papers does. Coverage is limited, though: three alphaXiv searches and most hits judged from snippets only. So the claim should be phrased as "to our knowledge", and a broader search (Semantic Scholar or Google Scholar; terms such as "delayed generalization dynamics model", "grokking reinforcement learning", "grokking Sokoban") is warranted before submission.

2. **Closest threat: 2609.39604 (Guo & Liu).**
   - **Overlap:**
     - GoL on a torus as a world-model testbed.
     - CNN vs transformer comparison.
     - Pixel vs rollout accuracy.
     - Abrupt "escape" training dynamics with an inference-vs-recall check (L2 vs L3).
   - **Gap:** they have no finite dataset, no memorisation phase, no weight decay or dataset-size study and no planning, so their dynamics are a plateau at a marginal predictor, not grokking.
   - **Required action:** cite it prominently. State the differences explicitly: a fixed rule learned in the weights, a finite training set, a delay after fitting, the controlling factors, and the planning consequences. Drop any claim to be first to show that world models score well per pixel but fail at rollout, or that CNNs and transformers differ on GoL.

3. **Not novel as standalone findings.** If our results show any of the following, present them as replications in a new domain and cite 2609.10657, 2606.13753, 2610.35112 and 2609.26679:
   - Weight-decay thresholds.
   - Data size mattering more than model size.
   - Weight-norm compression.
   - Effective-rank drops at grokking.

4. **Defensible contributions:**
   - Grokking measured directly in action-conditioned world models.
   - Direct memorisation measurement via the replay probe. This needs a properly calibrated null, per 2610.00251; otherwise reviewers can dismiss copy rates as thresholded scores.
   - Data diversity as a factor distinct from data size.
   - Whether planning only works after grokking.
   - Transfer to IRIS and DreamerV3.

   Note that 2608.30692 shows standard backbones can fit training lengths without the rule at the end of training. That supports our motivation but does not study the time course.

**Verdict:** the core claim is probably still novel. It is narrower than it sounds, and the closest paper (2609.39604) must be addressed head-on. Change the wording from "no prior paper on grokking in world models" to "to our knowledge, the first systematic study of delayed generalisation in action-conditioned world models, and of its consequences for planning".
