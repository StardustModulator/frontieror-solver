# Baselines — 6 testing problems × 6 benchmark instances, 60 s

| problem | instance | status | objective | reference | score | runtime s | peak RSS MB |
|---|---|---|---:|---:|---:|---:|---:|
| cordeau2006 | tiny_instance (public) | feasible | 313.185 | 313.185 (optimal) | 1.0000 | 55.9 | 51 |
| cordeau2006 | large_instance_1 | feasible | 475.297 | 497.126 (incumbent) | 1.0459 | 55.9 | 53 |
| cordeau2006 | large_instance_2 | feasible | 325.365 | 329.557 (incumbent) | 1.0129 | 55.9 | 53 |
| cordeau2006 | large_instance_3 | feasible | 243.75 | 243.75 (optimal) | 1.0000 | 55.9 | 53 |
| cordeau2006 | large_instance_4 | feasible | 506.505 | 508.663 (incumbent) | 1.0043 | 55.9 | 53 |
| cordeau2006 | large_instance_5 | feasible | 131.09 | 131.09 (optimal) | 1.0000 | 55.9 | 51 |
| fischetti1998 | tiny_instance (public) | feasible | 287 | 287 (optimal) | 1.0000 | 9.0 | 167 |
| fischetti1998 | large_instance_1 | feasible | 17388 | 17388 (optimal) | 1.0000 | 5.6 | 204 |
| fischetti1998 | large_instance_2 | feasible | 9528 | 9528 (optimal) | 1.0000 | 6.3 | 226 |
| fischetti1998 | large_instance_3 | feasible | 20169 | 20169 (optimal) | 1.0000 | 12.5 | 230 |
| fischetti1998 | large_instance_4 | feasible | 23368 | 23368 (optimal) | 1.0000 | 12.0 | 210 |
| fischetti1998 | large_instance_5 | feasible | 25982 | 25982 (optimal) | 1.0000 | 4.6 | 187 |
| barnhart2000 | tiny_instance (public) | feasible | 64 | 64 (optimal) | 1.0000 | 55.9 | 38 |
| barnhart2000 | large_instance_1 | feasible | 4956 | 4951 (optimal) | 0.9990 | 55.9 | 155 |
| barnhart2000 | large_instance_2 | feasible | 4372 | 4368 (optimal) | 0.9991 | 55.9 | 115 |
| barnhart2000 | large_instance_3 | feasible | 4771 | 4771 (optimal) | 1.0000 | 55.9 | 126 |
| barnhart2000 | large_instance_4 | feasible | 5180 | 5180 (optimal) | 1.0000 | 55.9 | 121 |
| barnhart2000 | large_instance_5 | feasible | 4766 | 4761 (optimal) | 0.9990 | 55.5 | 206 |
| hoffman1993 | tiny_instance (public) | feasible | 16 | 16 (optimal) | 1.0000 | 0.3 | 54 |
| hoffman1993 | large_instance_1 | feasible | 657 | 657 (incumbent) | 1.0000 | 55.4 | 154 |
| hoffman1993 | large_instance_2 | feasible | 229 | 229 (optimal) | 1.0000 | 0.6 | 70 |
| hoffman1993 | large_instance_3 | feasible | 447 | 207 (incumbent) | 0.4631 | 55.4 | 191 |
| hoffman1993 | large_instance_4 | feasible | 331 | 331 (incumbent) | 1.0000 | 57.6 | 148 |
| hoffman1993 | large_instance_5 | feasible | 180 | 180 (optimal) | 1.0000 | 52.9 | 211 |
| bodur2017 | tiny_instance (public) | feasible | 74706.1 | 74706.1 (optimal) | 1.0000 | 54.4 | 314 |
| bodur2017 | large_instance_1 | feasible | 63760.2 | 63727.5 (optimal) | 0.9995 | 52.2 | 451 |
| bodur2017 | large_instance_2 | feasible | 54336.1 | 54529.8 (incumbent) | 1.0036 | 54.0 | 355 |
| bodur2017 | large_instance_3 | feasible | 48283.7 | 48283.7 (optimal) | 1.0000 | 49.0 | 401 |
| bodur2017 | large_instance_4 | feasible | 48495.9 | 48495.9 (optimal) | 1.0000 | 51.0 | 450 |
| bodur2017 | large_instance_5 | feasible | 50576 | 50576 (optimal) | 1.0000 | 55.2 | 473 |
| nagy2015 | tiny_instance (public) | feasible | 948 | 948 (optimal) | 1.0000 | 55.8 | 14 |
| nagy2015 | large_instance_1 | feasible | 13207 | 13986 (incumbent) | 1.0590 | 55.9 | 19 |
| nagy2015 | large_instance_2 | feasible | 3080 | 3652 (incumbent) | 1.1857 | 55.9 | 19 |
| nagy2015 | large_instance_3 | feasible | 12407 | 13361 (incumbent) | 1.0769 | 55.9 | 19 |
| nagy2015 | large_instance_4 | feasible | 3077 | 3423 (incumbent) | 1.1124 | 55.9 | 19 |
| nagy2015 | large_instance_5 | feasible | 13183 | 13762 (incumbent) | 1.0439 | 55.9 | 19 |

## Per problem

| problem | mean score | feasible | mean time share | mean runtime s |
|---|---:|---:|---:|---:|
| cordeau2006 | 1.0105 | 6/6 | 0.932 | 55.9 |
| fischetti1998 | 1.0000 | 6/6 | 0.139 | 8.3 |
| barnhart2000 | 0.9995 | 6/6 | 0.930 | 55.8 |
| hoffman1993 | 0.9105 | 6/6 | 0.618 | 37.0 |
| bodur2017 | 1.0005 | 6/6 | 0.877 | 52.6 |
| nagy2015 | 1.0797 | 6/6 | 0.932 | 55.9 |

**Overall mean score** (problems weighted equally): 1.0001  
**Problems with every instance feasible**: 6/6  
**Overall mean time share**: 0.7379

## Run settings

- algo_root: baselines
- time_limit_s: 60
- jobs: 3
- mem_mode: both
- wall_s: 550.9
- date: 2026-12-16 12:05:48 IST
- python: 3.12.16
