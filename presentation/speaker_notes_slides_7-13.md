# Speaker notes, slides 7–13

Talking points for each slide, about 1.5 minutes per slide. The slides show the claims; these notes carry the reasoning behind them.

## 7 · Two models, one set of inputs
- Both models see exactly the same windows: frame features, past actions, the task, and elapsed time. So if one scores higher, it's because of the model, not the information it got.
- **XGBoost** flattens the window into one long row. It's a strong default for feature vectors, and it can still use time, because each time step has its own columns.
- **The CNN** slides small filters along the window. It's built to learn how frames change over time, and that's why we expected it to win.
- **24 s window:** collecting four logs takes about 21–28 s of chopping, so the window covers the whole effort. We spread 16 frames 32 steps apart to keep the input small. We also add a running count of every action, a cheap summary of everything earlier.
- **1.6 s window:** 32 consecutive frames. It sees fine motion, but only the last moment.
- **Two controls:** "latest frame only" asks whether history helps at all. The time rule, a fixed deadline, asks whether looking at the game beats waiting.

## 8 · Inside the temporal CNN
- The code is there to show two guarantees, not to be read line by line.
- **No peeking:** `F.pad(h, (pad, 0))` pads on the *left* only. The output at step t can only depend on steps up to t, as it must for a monitor running live.
- **Full view:** the head reads `h[:, :, -1]`, the newest frame, and it only works if that frame can "see" the whole window.
- **Why dilations 1, 2, 4:** each layer looks twice as far back as the last. Reach = 1 + (k − 1) × 7 frames. With k = 4, the three layers reach 4, then 10, then 22 frames, which covers the 16-frame window (the bars). For the 32-frame window, k = 6 reaches 36.
- **What goes wrong without dilations:** three layers of width 4 would only see the last 10 frames, so most of the history couldn't reach the output, and a comparison of "history vs. no history" would be unfair to the CNN.

## 9 · Results: looking beats waiting
- **How to read it:** macro-F1 scores every step and averages over logs and dirt, so neither task dominates. 1.0 would mean every step classified correctly.
- **Time rule:** it says "done" after a fixed time, which is what you'd do without a monitor. Every monitor beat it. The history monitors win by +0.13 to +0.21, and the paired confidence intervals stay above zero. (Paired means both monitors are scored on the same resampled test worlds, so a hard world counts against both.)
- **The hypothesis:** the CNN never beat XGBoost. In all four comparisons (two scenarios × two windows), the difference was between −0.08 and −0.004, and no interval excluded zero.
- **Why trees can keep up:** once the window is flattened, trees already "see" time through the column positions and the action counts.

## 10 · History helped in one scenario, not the other
- In the forest scenario, adding 24 s of history raised macro-F1 by about 0.09 for both models. In the equipped scenario it added nothing.
- **Why we trust this:** both scenarios use the same 50 test worlds, so we compared the gain world by world, resampled 2,000 times. Forest minus equipped is +0.095 for XGBoost and +0.133 for the CNN, and both intervals exclude zero. We decided on this test before we collected the equipped data, so it's not something we went looking for afterwards.
- **Why only with 24 s:** cutting one log by hand takes about 3 s. A 1.6 s window can't watch it happen, and with it the gap disappears.
- **Practical takeaway:** history isn't free performance. It's worth adding when progress unfolds over tens of seconds.

## 11 · Where the models made mistakes
- **How to read it:** every test trial is lined up at the moment its fourth log arrives, at 0. Errors left of 0 are false alarms. Errors right of 0 are completions the monitor missed.
- **Before completion:** errors rise as completion approaches. The monitors see the chopping and anticipate the finish.
- **After completion (the key difference):** in the forest, errors drop to about 15% within 100 steps, about 5 s. In the equipped scenario they stay high, especially for the CNN on logs.
- **How this connects to slide 10:** in the forest, history pays off by recognizing a finished task *sooner*, not by predicting it earlier.

## 12 · Could a monitor stop STEVE-1?
- **Why a replay counts as a real test:** a monitor can't affect the agent until it stops it, so replaying recorded trials gives exactly the step where an online monitor would have stopped.
- **The rule:** stop after k confident steps in a row. Single-step probabilities spike, so one confident step isn't enough. k is chosen on validation worlds; selected values ranged from 20 to 320 steps.
- **Results:**
  - **Time rule:** 70–77% of its stops come too early, partly because it also "stops" trials that never complete.
  - **Monitors:** 16–31% premature.
  - **The cost:** the monitors miss 11–22% of completions and tend to stop later.
- **Takeaway:** that's a good trade when stopping too early is the expensive mistake.

## 13 · What we learned, and how we know
- **(1) Looking beats waiting:** every history monitor beat the time rule in both scenarios and both windows, with paired intervals above zero.
- **(2) The CNN gave no advantage:** all four comparisons with XGBoost included zero, and the trees led each time.
- **(3) History helps when progress is slow and visible:**
  - the interaction test was planned in advance and came out significant;
  - it appears only with the long window;
  - the error timing shows *how* it helps: faster recognition after completion.
- **What we ruled out as the reason:**
  - *The label definition:* log counts never drop back.
  - *A tighter action-count signal with an axe:* the spread was actually wider.
  - *Agents wandering away:* they moved equally little in both scenarios.
- **Next step:** change one setting at a time (tool, spawn, guidance) to find what makes history useful.
