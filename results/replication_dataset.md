# Replication dataset

250 worlds x 2 tasks, 1,200 steps (60 s) per trial, STEVE-1 at guidance 7.0 from a forest spawn. A step is positive once the inventory has first held 4 target items (labels stay 1 afterwards).

| Split | Task | Trials | Reach target | Median first completion (step) | Positive steps | Count drops back |
|---|---|---|---|---|---|---|
| train | logs | 150 | 78 (52%) | 652 | 23% | 0 |
| train | dirt | 150 | 104 (69%) | 560 | 35% | 25 |
| val | logs | 50 | 26 (52%) | 548 | 26% | 0 |
| val | dirt | 50 | 33 (66%) | 395 | 39% | 10 |
| test | logs | 50 | 18 (36%) | 524 | 19% | 0 |
| test | dirt | 50 | 33 (66%) | 340 | 39% | 8 |
