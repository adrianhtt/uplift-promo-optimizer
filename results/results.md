# Benchmark Results

Surrogate: X/DR-learner PEHE 0.3314  |  S-learner PEHE 0.2900  (X-learner is -14% lower error)

## 1. Uplift quality: PEHE, Qini, ATE

### 1a. Learner comparison

| Learner | PEHE | ATE_hat | Qini_empirical | Qini_true |
| --- | --- | --- | --- | --- |
| S-learner | 0.2900 | -0.1490 | 0.1349 | 0.0251 |
| T-learner | 0.3539 | -0.1585 | 0.1331 | 0.0225 |
| X-learner | 0.3314 | -0.1497 | 0.1290 | 0.0236 |
| DR-learner | 0.4207 | -0.1596 | 0.1282 | 0.0198 |

### 1b. ATE bias (naive vs causal)

|  | ATE ($10 vs $0) |
| --- | --- |
| Naive (biased) | -0.4097 |
| True ATE | 0.0462 |
| S-learner | -0.1490 |
| T-learner | -0.1585 |
| X-learner | -0.1497 |
| DR-learner | -0.1596 |

- Naive diff-in-means ATE: **-0.4097** (biased by confounding)
- True ATE: **0.0462**
- X-learner ATE estimate: **-0.1497**

## 2. Allocation fight (true incremental profit, held-out customers)

| Policy | True_profit_$ | Spend_$ | ROI | Targeted_% | Pct_of_oracle | Solve_ms |
| --- | --- | --- | --- | --- | --- | --- |
| Treat-none | 0.0000 | 0.0000 | nan | 0.0000 | 0.0000 | 0.0000 |
| Treat-all ($10) | -17,562.0800 | 22,168.7100 | -0.7922 | 100.0000 | -877.0000 | 0.0000 |
| Random targeting | -8,830.9800 | 11,296.3300 | -0.7818 | 50.9000 | -441.0000 | 0.1000 |
| Response-model targeting | -3,716.7400 | 5,336.2600 | -0.6965 | 14.2000 | -185.6000 | 0.7000 |
| Greedy (uplift-ranked) | -516.4900 | 5,098.8800 | -0.1013 | 32.4000 | -25.8000 | 30.2000 |
| MILP (OR-Tools) | 1,570.3200 | 1,792.3800 | 0.8761 | 13.2000 | 78.4000 | 296.9000 |
| Oracle MILP (true pi) | 2,002.4300 | 2,413.7200 | 0.8296 | 16.1000 | 100.0000 | 293.2000 |

- MILP captures **78.4%** of oracle profit
- Treat-all profit: **$-17,562.08** (negative = wasteful)
- MILP vs Greedy: **+404.0%** (quota-binding advantage)

_Total benchmark runtime: 12s._