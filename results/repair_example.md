# Repair example: `formal-s0-b000-unavailable`

- update: **unavailable**, date 2011-01-14, seed 0
- portfolio value V0 = $100,396.09, cash = $48,704.58
- holdings: CVX +246, JNJ +147, PFE +1072
- executed: (none)
- unavailable: CAT
- original plan: CAT +206, CVX -34, JNJ +162, PFE -18, VZ +538
- original violations: **UNAVAILABLE_TRADE**

| tool | success | failure reason | change | time (ms) | new orders |
| --- | --- | --- | --- | --- | --- |
| R1 | False | UNDER_INVESTED | 0.1929 | 0.7 | CVX -34, JNJ +162, PFE -18, VZ +538 |
| R2 | True | - | 0.3218 | 0.1 | CVX -34, JNJ +162, PFE -18, VZ +903 |
| R3 | True | - | 0.3218 | 21.9 | CVX -34, JNJ +162, MSFT +154, PFE -16, VZ +779 |
