# FrontierOR | How much does extra time margin cost?

Local Nagy 2015 runs, one pass per setting, same 60 s deadline, 65% CPU quota and 3 GiB memory cap. Both large instances passed the feasibility checker in both runs.

|Instance|Solver budget|Time used|Objective (lower wins)|Proxy score|
|---|---:|---:|---:|---:|
|1|60 s|55.324 s|13137|1.06463|
|1|54 s|49.723 s|13147|1.06382|
|2|60 s|55.313 s|3088|1.18264|
|2|54 s|49.684 s|3154|1.15789|

Mean margin = 60 s minus measured runtime: 4.68 → 10.30 s. Mean proxy score: 1.1236 → 1.1109 (−1.14%). Most of the loss was on instance 2. Neither control timed out. This does not prove the reserve prevents timeouts or improves competition results.

Reproduce from the repo in a matched environment:
```sh
for n in 0 6; do
  uv run forlab run nagy2015 --instance large_instance_1 large_instance_2 --time-limit 60 --reserve-seconds "$n" --json "trial-$n.json"
done
```
The local harness gives the solver a shorter budget without moving the hard deadline. The setting is not packed into submissions. Reviewed head a4129d0; solver SHA-256 5778826509e0b3d39fcc1ea1a6d2e5552c76e32049d95ac807c077df6abc4133.
