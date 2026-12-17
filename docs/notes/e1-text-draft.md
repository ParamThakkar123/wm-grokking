# E1 text for §4.2: draft for Param (paper owner)

This replaces "A plausible reason, which we have not tested, …" in `paper/main.tex` §4.2 (lines ~243–251 on main). Pick the variant the GPU seeds support. Every number is a macro from `results/axes/axes.tex` (`python -m wm_grokking.axis_results`), which the paper would `\input` beside `numbers.tex`.

Condition for **A**: `\TurnStrongBlockedEarly` is near the K=1 level, and the seed range doesn't overlap `\StrongBlockedEarly`'s. Otherwise use **B**. For mixed results (weak habit closes the gap but strong doesn't), use B's frame with the numbers stated.

## Variant A: the explanation holds

> In this data, blocked moves occur only as bumps that repeat the previous move. A model could therefore learn "a repeated move into an obstacle does nothing" before it learns the same for a new move, and stronger habits make the repeated case more typical. We test this with data in which a bump instead turns to a random other direction that is also blocked. The share of blocked moves is matched (\TurnWeakBlockedShare\% and \TurnStrongBlockedShare\%), and no blocked move repeats the previous one. Trained on this data, models with $K=4$ frames get \TurnWeakBlockedEarly\% ($\prep=0.5$, range \TurnWeakBlockedEarlyMin--\TurnWeakBlockedEarlyMax\%) and \TurnStrongBlockedEarly\% ($\prep=0.997$, \TurnStrongBlockedEarlyMin--\TurnStrongBlockedEarlyMax\%) of blocked swaps right over steps 1k--3k. This is close to the one-frame controls (\WeakKOneBlockedEarly\% and \StrongKOneBlockedEarly\%), which cannot see the previous move. The delay comes from how blocked moves enter the data, not from the past frames as such. Turning bumps lower the share of repeated moves (\TurnWeakRepeatShare\% and \TurnStrongRepeatShare\%, against \WeakRepeatShare\% and \StrongRepeatShare\%), but this cannot explain the gap closing: at $K=1$ the habit strength makes little difference.

## Variant B: the explanation fails (or only partly holds)

> One explanation is that in this data blocked moves occur only as bumps that repeat the previous move. A model could then learn "a repeated move into an obstacle does nothing" before it learns the same for a new move. We tested this with data in which a bump instead turns to another blocked direction, with the share of blocked moves matched (\TurnWeakBlockedShare\% and \TurnStrongBlockedShare\%). Models trained on it still get only \TurnWeakBlockedEarly\% ($\prep=0.5$) and \TurnStrongBlockedEarly\% ($\prep=0.997$) of blocked swaps right over steps 1k--3k (ranges …), far below the one-frame controls. So the repeated bump is not the reason. Past frames delay blocked moves whatever form the bumps take, and we leave the mechanism open.

## Notes

- The early CPU result (seed 0, 8k steps, fp32) goes in the research log only and never in the paper. The paper uses GPU seeds 0–2 at 20k steps, as for every other number.
- The swap sets are identical to the paper's. All four datasets share the same training wall layouts, so `common_swap` keeps all 256 `test_new` episodes per set.
