# Mixed ZIP tiny replay

| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| cordeau2006 | tiny_instance (public) | feasible | 313.185 | 313.185 (optimal) | 1.0000 | 24.7 | 42 |
| fischetti1998 | tiny_instance (public) | feasible | 287 | 287 (optimal) | 1.0000 | 14.0 | 168 |
| barnhart2000 | tiny_instance (public) | feasible | 64 | 64 (optimal) | 1.0000 | 2.0 | 85 |
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 1.1 | 78 |
| bodur2017 | tiny_instance (public) | feasible | 74706.1 | 74706.1 (optimal) | 1.0000 | 5.0 | 69 |
| nagy2015 | tiny_instance (public) | feasible | 948 | 948 (optimal) | 1.0000 | 55.9 | 13 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| cordeau2006 | 1.0000 | 1/1 | 0.412 | 24.7 |
| fischetti1998 | 1.0000 | 1/1 | 0.233 | 14.0 |
| barnhart2000 | 1.0000 | 1/1 | 0.033 | 2.0 |
| hoffman1993 | 1.0000 | 1/1 | 0.019 | 1.1 |
| bodur2017 | 1.0000 | 1/1 | 0.084 | 5.0 |
| nagy2015 | 1.0000 | 1/1 | 0.931 | 55.9 |

**Overall mean score** (problems weighted equally): 1.0000  
**Problems with every instance feasible**: 6/6  
**Overall mean time share**: 0.2853

## Run settings

- algo_root: /home/stellarmodulator/sylvie/artifacts/frontier-1400/unpacked
- time_limit_s: 60
- reserve_seconds: 0
- budgets_s: {'cordeau2006': {'watchdog': 60, 'solver': 60}, 'fischetti1998': {'watchdog': 60, 'solver': 60}, 'barnhart2000': {'watchdog': 60, 'solver': 60}, 'hoffman1993': {'watchdog': 60, 'solver': 60}, 'bodur2017': {'watchdog': 60, 'solver': 60}, 'nagy2015': {'watchdog': 60, 'solver': 60}}
- jobs: 1
- mem_mode: both
- wall_s: 103.6
- date: 2026-12-20 14:10:07 IST
- python: 3.12.3
