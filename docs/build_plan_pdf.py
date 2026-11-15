"""Build the revised research plan PDF.

    python docs/build_plan_pdf.py   # writes E:/Projects/ICWM_2027_World_Models_Habits_Plan_v2.pdf
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

OUT = Path(__file__).resolve().parents[2] / "ICWM_2027_World_Models_Habits_Plan_v2.pdf"
TITLE = "ICWM 2027 – 'Do World Models Learn Habits Before Actions?' – research plan v2"

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONTS / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONTS / "ariali.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "cour.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-Bold")

BLUE = colors.HexColor("#1F4E79")
HEAD_BG = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EAF1F8")
BORDER = colors.HexColor("#B4C6DC")
GREY = colors.HexColor("#555555")

body = ParagraphStyle("body", fontName="Body", fontSize=10, leading=13.5, alignment=TA_LEFT,
                      spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Body-Bold")
headcell = ParagraphStyle("headcell", parent=cell, fontName="Body-Bold", textColor=colors.white)
h1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=22, leading=27, textColor=BLUE, spaceAfter=2)
sub = ParagraphStyle("sub", fontName="Body", fontSize=12, leading=15, textColor=GREY, spaceAfter=10)
h2 = ParagraphStyle("h2", fontName="Body-Bold", fontSize=15, leading=19, textColor=BLUE,
                    spaceBefore=10, spaceAfter=5)
h3 = ParagraphStyle("h3", fontName="Body-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=3)


def P(text: str, style: ParagraphStyle = body) -> Paragraph:
    return Paragraph(text, style)


def bullets(items: list[str], style: ParagraphStyle = body) -> ListFlowable:
    return ListFlowable([ListItem(P(t, style), leftIndent=12, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)


def table(rows: list[list[str]], widths: list[float], header: bool = True,
          first_bold: bool = False) -> Table:
    data = []
    for r, row in enumerate(rows):
        out = []
        for c, txt in enumerate(row):
            st = headcell if header and r == 0 else (cellb if first_bold and c == 0 else cell)
            out.append(P(txt, st))
        data.append(out)
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, BORDER), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
        for r in range(2, len(rows), 2):
            style.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def callout(html: str) -> Table:
    t = Table([[P(html, body)]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                           ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def footer(canv, doc) -> None:
    canv.saveState()
    canv.setFont("Body", 8)
    canv.setFillColor(GREY)
    canv.drawString(20 * mm, 12 * mm, TITLE)
    canv.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
    canv.restoreState()


def story() -> list:
    s: list = []
    s += [P("Do World Models Learn Habits Before Actions?", h1),
          P("Research and submission plan v2 for ICWM 2027 (International Conference on World Models)", sub)]
    s.append(table([
        ["Submission deadline", "December 22, 2026 (AoE). Internal target: <b>December 20</b>."],
        ["Conference", "May 24–26, 2027, New York Marriott Marquis, New York"],
        ["Submission areas", "Primary: 1 (Theory &amp; foundations). Secondary: 6 (Generalization)."],
        ["Format", "Max 9 pages + references/appendix; min 10pt; single-blind (names included); "
                   "searchable PDF; OpenReview"],
        ["Assumed resources", "1–2 people, 1–4 GPUs. Development so far on one RTX 3050 laptop GPU (4 GB)."],
        ["Plan date", "November 13, 2026 (v2; replaces the core question of the November 10 plan)"],
    ], [45, 125], header=False, first_bold=True))
    s.append(Spacer(1, 8))
    s.append(callout(
        "<b>Core question.</b> Does a world model learn its data collector's <b>habits</b> before it "
        "learns <b>what actions do</b>, and what makes it switch? A model trained on a predictable "
        "behaviour policy can predict the next state from context (where the agent was heading) "
        "without reading the action input. It scores well on held-out data from the same policy and "
        "fails as soon as a different action is taken, which is what planning and control do. When, "
        "during training, does the model switch from the habit to the action rule, and what controls "
        "it: policy predictability, weight decay, data, history length, architecture?"))

    s.append(P("Why the question changed", h2))
    s.append(bullets([
        "<b>The first pilot showed no grokking in the original setting.</b> Interactive Life with random "
        "actions and a single-frame state, 100 trajectories, weight decay 1.0: the model learned the "
        "rule <i>while</i> fitting the data, with no memorisation phase, and plateaued at about 79% "
        "(training) and 75% (new layouts) whole-grid accuracy by step 50k, limited by about one wrong "
        "cell in a thousand. The replay copy rate stayed at its null. With random actions and no "
        "history there is no shortcut to memorise.",
        "<b>The gap is open and on ICWM's own line of work.</b> ICWM is created by Randall Balestriero, "
        "Amir Zadeh and Yann LeCun. Balestriero co-authored <i>Deep Networks Always Grok</i> "
        "(arXiv 2402.15555) and <i>AnyGoal</i> (2610.26844, Oct 2026), which shows world models absorbing "
        "demonstrators' habits and failing on unseen state–action pairings across model families, but "
        "scores only finished models. Training time, weight decay and policy randomness are not studied. "
        "Targeted searches found no paper on habits-before-actions or grokking over training in world models.",
        "<b>Either outcome is a result.</b> A late switch gives a recipe for getting it; no switch says "
        "more training will not fix a habit-trained world model.",
        "<b>The code carries over.</b> Everything built for the original plan is reused; three pieces were added.",
    ]))

    s.append(P("Status (November 13)", h2))
    s.append(table([
        ["Component", "Status"],
        ["Environments (E1 Life, E2 Push-world), exact rules, exact image decoding",
         "Done and tested. Gymnasium envs, torchwm registry, Episode files."],
        ["Splits with zero-overlap checks; 10k-trajectory and low-diversity datasets",
         "Done (data/sweep)."],
        ["Grid transformer and CNN; training loop with log-scale checkpoints and resume",
         "Done; resume saves at every evaluation."],
        ["Metrics: rule probe, replay copy rate with null, rollouts, internal measures, planning",
         "Done and tested."],
        ["<b>New:</b> habit knob (momentum policy), history inputs (K frames, past actions), "
         "counterfactual swap probe", "Done and tested (18 tests); habit pilot not yet run."],
        ["Validation adapter: IRIS, Dreamer V2, DreamerV3 trained world-model-only on our episodes",
         "Done (14 tests). Default IRIS runs at about 0.1 steps/s on the laptop GPU."],
        ["Related work", "Four original papers read; pivot citations verified "
                         "(docs/pivot_citation_check.md)."],
        ["Paper skeleton", "Setup and metrics written; results sections empty until runs exist."],
    ], [95, 75]))

    s.append(P("Step-by-step plan", h2))
    s.append(P("Step 0 – Habit pilot and go/no-go (Nov 13–16)", h3))
    s.append(P("Push-world with the momentum policy: keep the previous move with probability "
               "<i>p</i> while it still moves the agent, otherwise turn to a different move that does "
               "(bumping into walls is never a habit). CNN first (fast), then the transformer."))
    s.append(table([
        ["Run", "Habit p", "History", "Role"],
        ["A", "0.97", "K = 4 frames + past actions", "Main condition: shortcut available"],
        ["B", "0.5", "K = 4 frames + past actions", "Control: weak habit"],
        ["C", "0.97", "K = 1 (current frame only)", "Control: shortcut impossible"],
    ], [15, 22, 60, 73]))
    s.append(Spacer(1, 4))
    s.append(table([
        ["Outcome", "Action"],
        ["<b>Go:</b> in A, held-out accuracy (same policy) saturates early while swap accuracy stays low "
         "and the habit rate high; the switch comes much later or not at all; B and C show little lag",
         "Proceed to Step 2."],
        ["Little or no lag", "Sharpen the habit (0.99, 0.997), frames only without past actions, longer "
                            "history, less data."],
        ["Still nothing by Nov 18", "Fallback framing: a memorisation and habit audit of world models; "
                                   "all code still applies."],
    ], [110, 60]))
    s.append(P("A CPU toy pilot (8×8 grid, numpy network) in a separate conversation reported a ~40× lag "
               "at 97% repetition. It has not been reproduced here; Step 0 is that reproduction.", small))

    s.append(P("Step 1 – Measurements (Nov 14–18)", h3))
    s.append(table([
        ["#", "Measure", "Definition"],
        ["1", "In-distribution accuracy", "Exact next-grid accuracy on held-out trajectories from the same policy."],
        ["2", "Swap accuracy / habit rate", "At habitual steps of held-out trajectories, swap in a different move "
              "whose effect differs: fraction predicting the move's true effect vs. the habit's effect."],
        ["3", "Rule accuracy", "Rule probe of held-out local configurations; new layouts."],
        ["4", "Replay copy rate", "Switch the actions of a training trajectory; fraction following the "
              "memorised continuation, against a null from unseen trajectories."],
        ["5", "Rollout accuracy", "At 1, 8 and 32 steps on new layouts."],
        ["6", "Internals", "Weight norm, effective rank, linear probes for previous- vs current-action "
              "information over training."],
    ], [8, 42, 120]))
    s.append(P("Switch step: first step from which swap accuracy stays ≥ 0.95. Fit step: in-distribution "
               "accuracy stays ≥ 0.99. Delay = switch step / fit step."))

    s.append(P("Step 2 – Sweep and phase diagrams (Nov 17–30)", h3))
    s.append(bullets([
        "Habit p: 0.5, 0.9, 0.97, 0.99, 0.997",
        "Weight decay: 0, 0.01, 0.1, 1.0",
        "Dataset size: 300, 1k, 4k trajectories (10k if compute allows)",
        "History: K = 1 and 4; frames only vs. frames + past actions on a subset",
        "Model: transformer and CNN; 2–3 seeds",
    ]))
    s.append(P("Output: phase diagram of habit p × weight decay (switch delay), with the K = 1 control. "
               "The CNN tier fits the laptop GPU; the transformer with history (401 tokens on 10×10) does not "
               "at full grid size, so it needs cloud GPUs, 8×8 grids or a reduced grid (authors' decision)."))

    s.append(P("Step 3 – Standard world models (Nov 24 – Dec 7)", h3))
    s.append(P("Train IRIS and DreamerV3 (adapter built) and LeWorldModel (arXiv 2603.19312; about 15M "
               "parameters, a few GPU-hours on one GPU, code public) world-model-only on the habit data. "
               "Score the swap probe across checkpoints by decoding predicted frames to grids (exact "
               "decoding). Default settings and with weight decay. If time allows, score AnyGoal's shifted "
               "tasks across checkpoints. If time is short, keep LeWM and IRIS."))

    s.append(P("Step 4 – Why it matters: planning (Dec 1–5)", h3))
    s.append(P("Plan on new Push-world layouts (BFS over imagined transitions; solvable levels generated by "
               "reverse play; already built) at checkpoints throughout training. Expected: planning fails while "
               "the model follows the habit, although held-out accuracy on the policy's own data looks fine, "
               "and recovers after the switch."))

    s.append(P("Step 5 – Mechanism and interventions (Dec 1–7)", h3))
    s.append(bullets([
        "Transformer vs. CNN; history length; frames only vs. explicit past actions.",
        "Probes for previous- vs. current-action information over training: when does the action input take over?",
        "Interventions that speed the switch: weight decay, action noise in the data, D4 augmentation, more layouts.",
    ]))

    s.append(P("Step 6 – Write the paper (Dec 8–19; numbers frozen Dec 12)", h3))
    s.append(table([
        ["Section", "Content"],
        ["1. Introduction", "Claim in the first paragraph: world models trained on a behaviour policy first "
                            "learn its habits and only later (if at all) what actions do; planning works only after the switch."],
        ["2. Related work", "AnyGoal and identifiability of controlled world models; grokking; "
                            "memorisation and generalisation in world models."],
        ["3. Setup", "Environments, momentum policy, history, swap probe; the main model is the dynamics core "
                     "of IRIS/Dreamer with the encoder removed."],
        ["4. Habits first", "Main curves (Figure 1)."],
        ["5. What controls the switch", "Phase diagrams (Figure 2)."],
        ["6. Why it matters", "Planning over training (Figure 3)."],
        ["7. Standard world models", "IRIS, DreamerV3, LeWM (Figure 5)."],
        ["8. Mechanism", "Transformer vs. CNN; action-information probes (Figure 4)."],
        ["9. Limitations", "Small, fully observable, exact-rule environments; deterministic dynamics."],
    ], [45, 125]))
    s.append(P("Figures: (1) in-distribution accuracy, swap accuracy and habit rate over training, log scale; "
               "(2) habit p × weight decay phase diagram of the switch delay; (3) planning success aligned with "
               "the switch; (4) transformer vs. CNN and probes; (5) IRIS / DreamerV3 / LeWM next to the main model.",
               small))

    s.append(P("Step 7 – Submit and protect priority (Dec 19–22)", h3))
    s.append(bullets([
        "Submit on OpenReview by December 20 (create author accounts first; choose the reviewing author).",
        "Post to arXiv and release the code at the same time. Balestriero's group is the obvious team to do this "
        "follow-up, so priority matters.",
    ]))

    s.append(KeepTogether([P("Who does what (two people)", h2), P("Roles are written as Author A and Author B; swap the names in. A owns the experiments, B owns "
               "validation, related work and the paper. Both decide the go/no-go together, and both freeze the "
               "numbers on Dec 12.")]))
    s.append(table([
        ["", "<b>Author A</b>: experiments lead", "<b>Author B</b>: validation and writing lead"],
        ["Owns", "Habit pilot, sweep, phase diagrams, mechanism probes, planning runs, compute (cloud GPUs), "
                 "the wm-grokking code", "IRIS / DreamerV3 / LeWM validation, reading list and related work, "
                                          "paper text and figures, OpenReview and arXiv logistics"],
        ["Nov 13–16", "Run the habit pilot (Step 0: runs A, B, C, CNN first); prepare the go/no-go curves",
         "Read the must-read papers below; write the related-work section; set up LeWM on the habit data; "
         "create OpenReview accounts for both authors"],
        ["Nov 17–23", "Finalise measurements; pilot sweep; choose hyperparameters; get cloud GPUs if needed",
         "Run IRIS / DreamerV3 / LeWM smoke runs on habit data; check frame decoding and the swap probe on "
         "their checkpoints; write Setup (Section 3)"],
        ["Nov 24–30", "Full sweep (habit p × weight decay × data × history × model); phase diagrams",
         "Reduced validation grid (2 data sizes × 2 weight decays × 2 seeds); Figure 5 pipeline"],
        ["Dec 1–7", "Planning over training (Figure 3); mechanism probes and interventions (Figure 4)",
         "Finish validation runs; draft Sections 1, 2, 7 and 9; pick the reviewing author"],
        ["Dec 8–14", "Re-run anything unstable; produce final figures; numbers frozen Dec 12",
         "Full draft; internal review of claims against the numbers"],
        ["Dec 15–22", "Release the code (clean repo, README, data scripts)",
         "Polish, format check (9 pages, ≥10pt, searchable PDF), submit Dec 20, post to arXiv"],
    ], [24, 73, 73], first_bold=True))
    s.append(P("If only one person is available: drop DreamerV3 (keep IRIS and LeWM), run the sweep on the CNN "
               "tier plus a reduced transformer grid, and cut the interventions to weight decay and action noise.",
               small))

    s.append(P("Papers to read and cite", h2))
    s.append(P("Priority 1 is required before writing; priority 2 for the related-work section; priority 3 if time "
               "allows. Papers marked * were not checked in this session (classics, ids from memory): verify "
               "the id before citing. All others were checked to exist (docs/pivot_citation_check.md, "
               "docs/related_work_notes.md)."))
    s.append(table([
        ["Pri.", "Paper", "What to take from it"],
        ["1", "AnyGoal, arXiv 2610.26844 (Nam, Mahajan, Le Lidec, Balestriero, Klindt)",
         "The closest work: world models absorb demonstrators' habits and fail on unseen state–action pairs. "
         "We add the training-time view. Cite prominently."],
        ["1", "On the Identifiability of Controlled World Models, 2607.22430",
         "Theory for counterfactual error under a non-exploring policy (1/σ² is a worst-case bound)."],
        ["1", "Causal confusion in imitation learning, de Haan et al. 2019, 1905.11979*",
         "Copying past actions as a shortcut in behaviour cloning: the policy-side analogue of our habit shortcut."],
        ["1", "Fighting copycat agents in behavioral cloning from observation histories, Wen et al. 2020, 2010.14876*",
         "Shows history makes the copycat shortcut worse, which is why our history (K) knob matters."],
        ["1", "Deep Networks Always Grok, Humayun, Balestriero, Baraniuk, 2402.15555",
         "Grokking framing from ICWM's creator."],
        ["1", "LeWorldModel, 2603.19312 (Maes, Le Lidec, Scieur, LeCun, Balestriero)",
         "Validation model: about 15M parameters, a few GPU-hours, public code."],
        ["2", "Grokking, Power et al. 2022, 2201.02177*", "The original grokking paper."],
        ["2", "Omnigrok, Liu et al. 2022, 2210.01117*", "Weight norm and weight decay as the drivers of grokking."],
        ["2", "Progress measures for grokking, Nanda et al. 2023, 2301.05217*",
         "Mechanistic view of the switch; template for our probes."],
        ["2", "Kataria, 2609.10657", "Grokking scaling laws and a weight-decay threshold (replicate, do not claim)."],
        ["2", "Shortcut learning in deep neural networks, Geirhos et al. 2020, 2004.07780*",
         "General framing for shortcuts; the habit is one."],
        ["2", "IRIS, Micheli et al. 2022, 2209.00588*; DreamerV3, Hafner et al. 2023, 2301.04104*",
         "The standard world models we validate on."],
        ["2", "Guo &amp; Liu, 2609.39604", "World models on cellular automata; CNN vs. transformer; pixel vs. rollout."],
        ["2", "Kang et al., 2411.02385", "Video models generalise by case-based imitation, not laws."],
        ["3", "SmallWorlds, 2511.23465", "Controlled-dynamics benchmark across world-model families."],
        ["3", "CAER, 2608.30897", "Closest training-time view of world-model losses."],
        ["3", "Imagined Memorisation (ICML 2026)", "Membership inference on DreamerV3 and IRIS; arXiv id not found."],
        ["3", "Exact tests for memorization, 2610.00251", "How to calibrate a memorisation statistic (our nulls)."],
        ["3", "Can video world models track unobserved state?, 2608.30692",
         "Fitting the training length without learning the rule."],
        ["3", "Probing world-model representations, 2603.21546", "Probe protocol and controls on IRIS and DIAMOND."],
    ], [11, 80, 79]))

    s.append(KeepTogether([P("Timeline", h2), table([
        ["Week", "Dates", "Milestone"],
        ["1", "Nov 13–16", "Habit pilot (Step 0); <b>go/no-go on Nov 16</b>"],
        ["2", "Nov 17–23", "Measurements final, pilot sweep, hyperparameters; compute decision"],
        ["3", "Nov 24–30", "Full sweep and phase diagrams; IRIS / DreamerV3 / LeWM set up on habit data"],
        ["4", "Dec 1–7", "Planning, mechanism, interventions; validation runs"],
        ["5", "Dec 8–14", "Full draft; <b>numbers frozen Dec 12</b>"],
        ["6", "Dec 15–22", "Polish, submit Dec 20, post to arXiv"],
    ], [15, 30, 125])]))

    s.append(P("Risks and mitigations", h2))
    s.append(table([
        ["Risk", "Mitigation"],
        ["No habit shortcut appears", "Sharper habit, frames-only history, less data; report with the K = 1 control."],
        ["The switch never happens", "That is the result: habit-trained world models need data or regularisation "
                                     "fixes, quantified by the sweep."],
        ["Someone publishes first", "Post to arXiv early; frame as the training-time complement of AnyGoal."],
        ["Compute (laptop GPU throttles at 87 °C; low RAM stops long runs)",
         "CNN tier locally; transformer tier on cloud or lab GPUs, or 8×8 grids."],
        ["Reviewers ask 'is this really a world model?'", "Multi-step rollouts and planning, standard world "
                                                         "models (IRIS, DreamerV3, LeWM), reward/termination heads."],
        ["Venue indexing unknown", "Archival proceedings are promised without a named publisher; check if it matters."],
    ], [65, 105]))
    return s


def main() -> None:
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=15 * mm, bottomMargin=19 * mm,
                            title="Do World Models Learn Habits Before Actions? Research plan v2",
                            author="ICWM 2027 plan")
    doc.build(story(), onFirstPage=footer, onLaterPages=footer)
    print(OUT)


if __name__ == "__main__":
    main()
