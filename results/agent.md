# Agent-written algorithms (best per problem)

> **Legacy v1 notice (16 Dec 2026):** These scores (`1.0172` overall, `private_only: false`) were produced by the v1 Claude-only loop before the v2 frozen dev/held-out split and private-only scoring gates. They include the public `tiny_instance` in the mean and are kept for historical comparison only; see `docs/STATUS.md` for Dec 26 v2 status and live leaderboard context.
| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| cordeau2006 | tiny_instance (public) | feasible | 313.185 | 313.185 (optimal) | 1.0000 | 24.4 | 44 |
| cordeau2006 | large_instance_1 | feasible | 475.297 | 497.126 (incumbent) | 1.0459 | 55.3 | 46 |
| cordeau2006 | large_instance_2 | feasible | 324.782 | 329.557 (incumbent) | 1.0147 | 55.3 | 45 |
| cordeau2006 | large_instance_3 | feasible | 243.75 | 243.75 (optimal) | 1.0000 | 55.3 | 46 |
| cordeau2006 | large_instance_4 | feasible | 506.667 | 508.663 (incumbent) | 1.0039 | 55.3 | 45 |
| cordeau2006 | large_instance_5 | feasible | 131.09 | 131.09 (optimal) | 1.0000 | 24.9 | 44 |
| fischetti1998 | tiny_instance (public) | feasible | 287 | 287 (optimal) | 1.0000 | 4.1 | 116 |
| fischetti1998 | large_instance_1 | feasible | 17388 | 17388 (optimal) | 1.0000 | 12.6 | 233 |
| fischetti1998 | large_instance_2 | feasible | 9528 | 9528 (optimal) | 1.0000 | 22.0 | 295 |
| fischetti1998 | large_instance_3 | feasible | 20169 | 20169 (optimal) | 1.0000 | 29.9 | 263 |
| fischetti1998 | large_instance_4 | feasible | 23368 | 23368 (optimal) | 1.0000 | 5.7 | 191 |
| fischetti1998 | large_instance_5 | feasible | 25982 | 25982 (optimal) | 1.0000 | 31.7 | 249 |
| barnhart2000 | tiny_instance (public) | feasible | 64 | 64 (optimal) | 1.0000 | 2.1 | 82 |
| barnhart2000 | large_instance_1 | feasible | 4951 | 4951 (optimal) | 1.0000 | 54.7 | 183 |
| barnhart2000 | large_instance_2 | feasible | 4373 | 4368 (optimal) | 0.9989 | 55.2 | 169 |
| barnhart2000 | large_instance_3 | feasible | 4773 | 4771 (optimal) | 0.9996 | 55.4 | 193 |
| barnhart2000 | large_instance_4 | feasible | 5180 | 5180 (optimal) | 1.0000 | 55.2 | 206 |
| barnhart2000 | large_instance_5 | feasible | 4764 | 4761 (optimal) | 0.9994 | 55.2 | 221 |
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 0.6 | 73 |
| hoffman1993 | large_instance_1 | feasible | 657 | 657 (incumbent) | 1.0000 | 56.7 | 706 |
| hoffman1993 | large_instance_2 | feasible | 229 | 229 (optimal) | 1.0000 | 1.8 | 187 |
| hoffman1993 | large_instance_3 | feasible | 192 | 207 (incumbent) | 1.0781 | 54.7 | 680 |
| hoffman1993 | large_instance_4 | feasible | 331 | 331 (incumbent) | 1.0000 | 25.4 | 333 |
| hoffman1993 | large_instance_5 | feasible | 180 | 180 (optimal) | 1.0000 | 36.1 | 384 |
| bodur2017 | tiny_instance (public) | feasible | 74706.1 | 74706.1 (optimal) | 1.0000 | 3.1 | 68 |
| bodur2017 | large_instance_1 | feasible | 63726.6 | 63727.5 (optimal) | 1.0000 | 21.5 | 123 |
| bodur2017 | large_instance_2 | feasible | 54336.1 | 54529.8 (incumbent) | 1.0036 | 14.5 | 124 |
| bodur2017 | large_instance_3 | feasible | 48283.7 | 48283.7 (optimal) | 1.0000 | 7.1 | 124 |
| bodur2017 | large_instance_4 | feasible | 48495.9 | 48495.9 (optimal) | 1.0000 | 7.9 | 122 |
| bodur2017 | large_instance_5 | feasible | 50576 | 50576 (optimal) | 1.0000 | 22.4 | 123 |
| nagy2015 | tiny_instance (public) | feasible | 948 | 948 (optimal) | 1.0000 | 3.1 | 30 |
| nagy2015 | large_instance_1 | feasible | 13175 | 13986 (incumbent) | 1.0616 | 55.3 | 41 |
| nagy2015 | large_instance_2 | feasible | 3084 | 3652 (incumbent) | 1.1842 | 55.3 | 48 |
| nagy2015 | large_instance_3 | feasible | 12363 | 13361 (incumbent) | 1.0807 | 55.3 | 40 |
| nagy2015 | large_instance_4 | feasible | 3112 | 3423 (incumbent) | 1.0999 | 55.4 | 48 |
| nagy2015 | large_instance_5 | feasible | 13132 | 13762 (incumbent) | 1.0480 | 55.3 | 40 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| cordeau2006 | 1.0108 | 6/6 | 0.751 | 45.1 |
| fischetti1998 | 1.0000 | 6/6 | 0.294 | 17.7 |
| barnhart2000 | 0.9996 | 6/6 | 0.772 | 46.3 |
| hoffman1993 | 1.0130 | 6/6 | 0.487 | 29.2 |
| bodur2017 | 1.0006 | 6/6 | 0.213 | 12.8 |
| nagy2015 | 1.0791 | 6/6 | 0.777 | 46.6 |

**Overall mean score** (problems weighted equally): 1.0172  
**Problems with every instance feasible**: 6/6  
**Overall mean time share**: 0.549

## Run settings

- algo_root: algorithms
- time_limit_s: 60
- jobs: 1
- mem_mode: both
- wall_s: 1201.5
- date: 2026-12-16 16:53:35 IST
- python: 3.12.16
