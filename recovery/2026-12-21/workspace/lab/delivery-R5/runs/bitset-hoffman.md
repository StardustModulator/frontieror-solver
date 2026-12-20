# Benchmark

| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 0.3 | 46 |
| hoffman1993 | large_instance_1 | feasible | 657 | 657 (incumbent) | 1.0000 | 6.9 | 107 |
| hoffman1993 | large_instance_2 | feasible | 229 | 229 (optimal) | 1.0000 | 1.6 | 65 |
| hoffman1993 | large_instance_3 | feasible | 707 | 207 (incumbent) | 0.2928 | 6.3 | 129 |
| hoffman1993 | large_instance_4 | feasible | 331 | 331 (incumbent) | 1.0000 | 7.5 | 108 |
| hoffman1993 | large_instance_5 | feasible | 180 | 180 (optimal) | 1.0000 | 7.6 | 151 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| hoffman1993 | 0.8821 | 6/6 | 0.503 | 5.0 |

**Overall mean score** (problems weighted equally): 0.8821  
**Problems with every instance feasible**: 1/1  
**Overall mean time share**: 0.5034

## Run settings

- algo_root: ../../worktrees/frontieror-solver-feat-validated-improvement/baselines
- time_limit_s: 10
- jobs: 1
- mem_mode: both
- wall_s: 31.2
- date: 2026-12-19 18:57:14 IST
- python: 3.12.3
