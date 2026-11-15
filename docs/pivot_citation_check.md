# Pivot citation check (2026-11-11)

Sources: alphaXiv full text / PDF pages unless noted. "Read" = text read beyond abstract.

| # | Item | Exists | Claim supported | ID |
|---|------|--------|-----------------|----|
| 1 | Video WMs track unobserved states | Y | Y (title/content match) | 2608.30692 |
| 2 | Conventional WMs fail on CA | Y | Y | 2609.39604 |
| 3 | AnyGoal | Y | Balestriero author: Y; habits/model families: Y; no training-dynamics study: Y (by full-text search) | 2610.26844 |
| 4 | Deep Networks Always Grok | Y | Y | 2402.15555 |
| 5 | ICWM creators | Y (site) | Y | icwm.cc/about |
| 6 | LeWorldModel | Y | Y (15M params, single GPU, few hours; code public) | 2603.19312 |
| 7 | Identifiability of Controlled WMs | Y | Partly (1/sigma^2 is an attainable amplification, not a general rate) | 2607.22430 |
| 8 | Imagined Memorisation | Y (ICML 2026 listing) | Partly (from listing abstract only; no arXiv id found) | none found |
| 9 | SmallWorlds | Y | Y | 2511.23465 |
| 10 | Kang et al. physical law | Y | Y | 2411.02385 |
| 11 | Training-time habits-first / grokking in WMs | No direct hit | n/a | see below |

## 1. arXiv 2608.30692
- "Can Video World Models Track Unobserved World States?" Joonghyuk Shin, Yicong Hong, Jaesik Park, Xun Huang (SNU, Roblox). v1 31 Aug 2026, v2 28 Sep 2026 (arXiv abs page).
- The id exists and the content matches the title: an action-conditioned video "Shell Game" (S5 state tracking); standard backbones fail to extrapolate; negative-eigenvalue linear attention and LaCT fast weights succeed. Read: the alphaXiv report, not the raw text.

## 2. arXiv 2609.39604
- "Why Do Conventional World Models Fail to Learn Cellular Automata?" Shaoyang Guo, Ziming Liu (Meta Circle / PKU / Tsinghua). The PDF header date is September 26, 2026.
- Quote: "Conventional architectures predict most pixels correctly yet rarely complete a rollout: a CNN predicts 96.3% of cells but completes 18.9% of rollouts; a joint diffusion model completes none."
- It covers the Game of Life, CNN vs transformer, and pixel (cell) vs rollout accuracy. Quote: "two-dimensional rotary positions lift a transformer from 39.1% to 100% on the Game of Life". Read: abstract and introduction in full text.

## 3. AnyGoal, arXiv 2610.26844
- "AnyGoal: On World Model Generalization Beyond Expert Rollouts". Heejeong Nam, Divyat Mahajan, Quentin Le Lidec, **Randall Balestriero**, David Klindt (Brown, CSHL, Mila, NYU). alphaXiv lists it as published 2026-10-19. The PDF stamp reads "arXiv:2610.26844v2 [cs.AI] 28 Oct 2026".
- Habits claim: supported. Quote (Sec 5.4): "a world model trained on expert rollouts may exploit correlations between states and the actions typically taken by the expert, rather than learning the effects of the supplied action." On model families, the abstract says: "Across multiple environments and world-model families, we find that current models consistently exhibit failures under these recombinations." Models include DINO-WM, LeWM and DriftWorld.
- Training dynamics, weight decay and policy randomness: I found no study of any of these. I searched the full text (about 3.3k lines) rather than reading all of it. Weight decay appears only as an AdamW hyperparameter. Tables 6 and 7 report one "selected checkpoint" per model, with official LeWM and DINO-WM checkpoints or a fixed epoch. The data are expert rollouts ("Episodes mix clean, noisy, and variable-..." describes the dataset; noise is not swept). The claim that it scores only finished models is consistent with the text.

## 4. arXiv 2402.15555
- "Deep Networks Always Grok and Here is Why". Ahmed Imtiaz Humayun, Randall Balestriero, Richard Baraniuk. Id and authors confirmed. Read: alphaXiv report only.

## 5. ICWM (icwm.cc)
- The International Conference on World Models takes place May 23-26, 2027 at the NYC Marriott Marquis. The homepage names no people. The /about page has a heading "Created by" listing Randall Balestriero (Brown / AMI), Amir Zadeh (Lambda) and Yann LeCun (NYU / AMI). Checked via WebFetch. The site says "Created by", not "organisers" or "founders".

## 6. LeWorldModel (LeWM), arXiv 2603.19312
- "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels". Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero. Published 2026-03-13; v2 is dated 24 Mar 2026.
- Quote: "With 15M parameters trainable on a single GPU in a few hours, LeWM plans up to 48x faster than foundation-model-based world models". The parameters split into a ViT-tiny encoder (about 5M) and a predictor (about 10M).
- Code is public: github.com/lucas-maes/le-wm (official, per web search), with checkpoints on Hugging Face. The paper does not give an exact GPU-hour figure; it says only "a few hours".

## 7. On the Identifiability of Controlled World Models, arXiv 2607.22430
- Xiangteng Zhang, Yang Guan, Bo Zhang, Hongyang Li, Ya-Qin Zhang, Shengbo Eben Li (Tsinghua, Didi, HKU). The v2 stamp reads 27 Jul 2026.
- Quote (Cor. 1): "The attainable factor in this construction grows as 1/sigma^2 and diverges in the deterministic-policy limit."
- Nuance: this is an attainable amplification (a constructed predictor with on-policy excess risk delta has counterfactual error delta/sigma^2). It is a lower-bound-type construction, not an upper bound. The paper says so: "This construction provides an attainable lower bound on counterfactual error amplification, rather than a uniform upper bound." The setting is a linear-Gaussian latent system. Describing it as "error grows like 1/sigma^2" overstates the result, so the claim is only partly supported.

## 8. "Imagined Memorisation"
- "Imagined Memorisation: Training-Data Leakage in Model-Based RL World Models" is listed on the ICML 2026 virtual site (icml.cc/virtual/2026/76618, also /70373 and /70374) under author Wang Ngai Ng. The listing does not make clear whether it is a main-track or workshop paper.
- The listing abstract describes a membership-inference audit of DreamerV3 and IRIS on 4 Atari games. Paraphrase from the listing: reconstruction attack AUC 0.999 (IRIS, Ms. Pac-Man, horizon 30); the loss-based attack fails.
- I found no arXiv id; the paper is not in the alphaXiv index. I did not read the paper itself, only the ICML listing via web search.

## 9. SmallWorlds, arXiv 2511.23465
- "SmallWorlds: Assessing Dynamics Understanding of World Models in Isolated Environments". Xinyi Li, Zaishuo Xia, Weyl Lu, Chenjie Hao, Yubei Chen (UC Davis, Open Path AI). Dated 28 Nov 2025.
- Quote: "we conduct comprehensive experiments in the fully observable state-space on representative architectures including Recurrent State-Space Model, Transformer, Diffusion model, and Neural ODE". Data are randomly collected episodes, not from a policy.

## 10. Kang et al., arXiv 2411.02385
- Bingyi Kang, Yang Yue, Rui Lu, Zhijie Lin, Yang Zhao, Kaixin Wang, Gao Huang, Jiashi Feng. ICML 2025 (PMLR 267).
- Quote: "the models fail to abstract general physical rules and instead exhibit 'case-based' generalization behavior, i.e., mimicking the closest training example". Verdict confirmed.

## 11. Training-time habits-first / grokking in world models
Searches: alphaXiv x4 (behaviour-policy shortcut + training dynamics; grokking + world model; action-conditioning use over training; membership/related), plus 1 web search.
**No paper found** that tracks, over training time, whether world models learn behaviour-policy regularities before action-conditioned dynamics, or that reports grokking in world models. All grokking hits are on generic or algorithmic tasks. Closest hits:
- 2608.30897 CAER (Fang et al., Aug 2026). **Read (PDF pages).** Sec 3.4 shows over training checkpoints that uniform MSE leads early and that action-effect reweighting overtakes it later; the paper frames this as the model learning background before action-dependent tokens. This is the closest to a training-time angle, but it is about loss reweighting and does not test behaviour-policy habits.
- 2609.31161 "I Act Therefore I Am" (Liu, Huang, Shi). **Read (PDF pages).** Identifiability of JEPA under action-induced variation; no training-time analysis.
- 2610.26844 AnyGoal. **Read (search of full text).** Behaviour-policy shortcuts, but only in finished models.
- 2607.22430 Identifiability of Controlled WMs. **Read.** Coverage sweep over sigma, but at the end of training only (5k AdamW steps).
- 2608.24885 "Do Robotic World Models Really Follow Actions?" (WorldSync). Seen only as a search snippet; not read.
- 2610.31716 "Does LeWorldModel Preserve Local Action Geometry?" Abstract only; studies action sensitivity of a pretrained LeWM.
- 2605.27078 "Two Speeds of Learning" and 2606.00230 "Pre-Training Analogue of Grokking in LMs". Abstract only; grokking or training dynamics, but not in world models.

Verdict: the "habits first, dynamics later over training time" question appears open as of 2026-11-11, within what these searches cover.
