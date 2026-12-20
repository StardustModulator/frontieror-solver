# Benchmark

| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 0.5 | 53 |
| hoffman1993 | large_instance_1 | feasible | 657 | 657 (incumbent) | 1.0000 | 6.8 | 106 |
| hoffman1993 | large_instance_2 | feasible | 229 | 229 (optimal) | 1.0000 | 0.4 | 65 |
| hoffman1993 | large_instance_3 | feasible | 976 | 207 (incumbent) | 0.2121 | 6.4 | 132 |
| hoffman1993 | large_instance_4 | feasible | 331 | 331 (incumbent) | 1.0000 | 7.6 | 107 |
| hoffman1993 | large_instance_5 | feasible | 180 | 180 (optimal) | 1.0000 | 7.6 | 153 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| hoffman1993 | 0.8687 | 6/6 | 0.488 | 4.9 |

**Overall mean score** (problems weighted equally): 0.8687  
**Problems with every instance feasible**: 1/1  
**Overall mean time share**: 0.4876

## Run settings

- algo_root: ../../worktrees/frontieror-solver-feat-validated-improvement/baselines
- time_limit_s: 10
- jobs: 1
- mem_mode: both
- wall_s: 30.2
- date: 2026-12-19 18:54:11 IST
- python: 3.12.3
