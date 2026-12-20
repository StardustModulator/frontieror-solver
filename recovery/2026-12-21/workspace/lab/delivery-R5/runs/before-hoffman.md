# Benchmark

| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 0.4 | 57 |
| hoffman1993 | large_instance_1 | feasible | 657 | 657 (incumbent) | 1.0000 | 6.7 | 108 |
| hoffman1993 | large_instance_2 | feasible | 229 | 229 (optimal) | 1.0000 | 0.7 | 71 |
| hoffman1993 | large_instance_3 | feasible | 968 | 207 (incumbent) | 0.2138 | 6.4 | 114 |
| hoffman1993 | large_instance_4 | feasible | 331 | 331 (incumbent) | 1.0000 | 7.6 | 137 |
| hoffman1993 | large_instance_5 | feasible | 180 | 180 (optimal) | 1.0000 | 7.6 | 159 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| hoffman1993 | 0.8690 | 6/6 | 0.490 | 4.9 |

**Overall mean score** (problems weighted equally): 0.8690  
**Problems with every instance feasible**: 1/1  
**Overall mean time share**: 0.4896

## Run settings

- algo_root: baselines
- time_limit_s: 10
- jobs: 1
- mem_mode: both
- wall_s: 30.3
- date: 2026-12-19 18:50:04 IST
- python: 3.12.3
