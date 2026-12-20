# Runtime slowdown x1.1 (time limit 60 s)

Projection, not a measurement: it scales wall time and keeps the recorded objectives. Solvers that stop on their own clock may finish in time on a slower machine, with a worse solution, so their timeouts here can be overstated and their quality loss is not shown.

## Private proxy score

| problem | before | after | loss | new timeouts | new skips | failed public instance |
|---|---:|---:|---:|---:|---:|---|
| cordeau2006 | 1.0129 | 0.2000 | 0.8129 | 4 | 0 | - |
| fischetti1998 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | - |
| barnhart2000 | 0.9996 | 0.0000 | 0.9996 | 5 | 0 | - |
| hoffman1993 | 1.0156 | 0.6000 | 0.4156 | 2 | 0 | - |
| bodur2017 | 1.0007 | 1.0007 | 0.0000 | 0 | 0 | - |
| nagy2015 | 1.0949 | 0.0000 | 1.0949 | 5 | 0 | - |
| **overall** | 1.0206 | 0.4668 | 0.5538 | 16 | 0 | |

## Earliest timeout

The slowdown factor (time limit / recorded runtime) at which each problem's first feasible run, public or private, reaches the limit. It does not depend on the factor above.

| problem | factor | instance |
|---|---:|---|
| cordeau2006 | 1.0851 | large_instance_3 |
| fischetti1998 | 1.8937 | large_instance_5 |
| barnhart2000 | 1.0830 | large_instance_3 |
| hoffman1993 | 1.0577 | large_instance_1 |
| bodur2017 | 2.6755 | large_instance_5 |
| nagy2015 | 1.0835 | large_instance_4 |

## Instances that newly fail

| problem | instance | recorded s | projected s | result | score lost |
|---|---|---:|---:|---|---:|
| cordeau2006 | large_instance_1 | 55.3 | 60.8 | timeout | 1.0459 |
| cordeau2006 | large_instance_2 | 55.3 | 60.8 | timeout | 1.0147 |
| cordeau2006 | large_instance_3 | 55.3 | 60.8 | timeout | 1.0000 |
| cordeau2006 | large_instance_4 | 55.3 | 60.8 | timeout | 1.0039 |
| barnhart2000 | large_instance_1 | 54.7 | 60.2 | timeout | 1.0000 |
| barnhart2000 | large_instance_2 | 55.2 | 60.7 | timeout | 0.9989 |
| barnhart2000 | large_instance_3 | 55.4 | 60.9 | timeout | 0.9996 |
| barnhart2000 | large_instance_4 | 55.2 | 60.7 | timeout | 1.0000 |
| barnhart2000 | large_instance_5 | 55.2 | 60.7 | timeout | 0.9994 |
| hoffman1993 | large_instance_1 | 56.7 | 62.4 | timeout | 1.0000 |
| hoffman1993 | large_instance_3 | 54.7 | 60.1 | timeout | 1.0781 |
| nagy2015 | large_instance_1 | 55.3 | 60.9 | timeout | 1.0616 |
| nagy2015 | large_instance_2 | 55.3 | 60.8 | timeout | 1.1842 |
| nagy2015 | large_instance_3 | 55.3 | 60.9 | timeout | 1.0807 |
| nagy2015 | large_instance_4 | 55.4 | 60.9 | timeout | 1.0999 |
| nagy2015 | large_instance_5 | 55.3 | 60.9 | timeout | 1.0480 |
