# Evaluation and scoring

> How each instance is judged and how the scores add up.

Source: <https://frontieror-challenge.com/docs/main/scoring>

## Which instances count

Every submission is scored on all of the open round's private Main-track instances. They are never published. Each problem's public instances run too, first, as a check on your algorithm, but they don't count towards the score.

## What can happen to an instance

Each instance's algorithm runs in its own sandbox. If it exits normally, the checker verifies the solution and recomputes its objective.

Each problem's public instances run first. If your algorithm fails on one of them (any result below that scores 0), the problem's remaining instances are skipped and score 0.

| Result                                  | Score  | Message                                                                                                                |
| --------------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------- |
| Feasible                                | Scored | –                                                                                                                      |
| Ran past the time limit                 | 0      | Time limit exceeded (60 s)                                                                                             |
| Used too much memory                    | 0      | Out of memory (limit 4096 MB), or Process was killed, most likely for exceeding the memory limit (4096 MB)             |
| Crashed                                 | 0      | Exited with code 1, or Killed by signal 11. On a public instance, followed by the last line of your algorithm's output |
| Could not start                         | 0      | Could not start the command: …                                                                                         |
| No solution file                        | 0      | The algorithm wrote no /work/out/solution.json                                                                         |
| Solution file too large                 | 0      | The solution file is too large                                                                                         |
| No algorithm for the problem            | 0      | No algorithm for *slug*: the archive has no *slug*/solve.py                                                            |
| Infeasible                              | 0      | Infeasible: followed by the constraints the solution violates                                                          |
| No objective                            | 0      | The solution has no numeric objective\_value                                                                           |
| The checker could not read the solution | 0      | Checker exited with code 1                                                                                             |
| Failed on a public instance             | 0      | Not run: the algorithm failed on public instance *name*                                                                |
| A problem on our side, 3 times          | 0      | Evaluation failed on our side                                                                                          |

An algorithm still running at its time limit scores 0 even if it has already written a solution. A problem on our side, such as a sandbox that fails to start, is retried a minute later; only after 3 failed tries does the instance score 0.

## Instance score

A feasible solution scores the ratio of its objective to the instance's reference objective, a frozen checker-accepted value. Matching the reference scores 1, a worse solution less, and a better one more, up to 2.

| Objective and reference                       | Minimize                | Maximize                |
| --------------------------------------------- | ----------------------- | ----------------------- |
| Both positive                                 | reference ÷ objective   | objective ÷ reference   |
| Both negative                                 | objective ÷ reference   | reference ÷ objective   |
| On opposite sides of 0, or the reference is 0 | 2 if better, 0 if worse | 2 if better, 0 if worse |

Equal values score 1, including both 0. The objective is the one the checker recomputes from your decisions. Infeasible solutions and solutions the checker rejects score 0.

## From instances to a submission score

Instance scores are averaged within each problem, then across problems, so every problem weighs the same however many instances it has. Only the private instances count. A problem without an algorithm counts with 0 on all its instances.

## Leaderboard

The three columns use the same problem scores. Each problem score is the average of its private instance scores.

- **Ranking score (avg. score on all released problems)**. Every released problem on this leaderboard. Unsubmitted problems count as zero. This score determines the ranking.
- **Avg. score on passed problems**. Only problems for which every private instance scored above zero. A zero or missing score on one private instance excludes the problem from this average.
- **Avg. score on submitted problems**. Only problems with a submitted algorithm count toward this average. Within each problem, a private test instance with a failed or missing result counts as zero.

For example, if six problems have been released, a team that submitted five and fully passed four has three different denominators. Its ranking score averages all six problem scores. Its passed average uses four, and its submitted average uses five. If any private test instance scores zero, the problem is excluded from the passed average. Its actual problem score still counts toward both the ranking score and the submitted average. A dash means the average has no qualifying problems.

- Main and Self-hosted have separate rankings. Each round uses the team’s highest-scoring completed submission. Ties go to the lower time share, then the earlier submission. A skipped round’s problems count as zero.
- Teams are ranked by ranking score, highest first. Equal scores are ranked by time used, lowest first: each private instance's algorithm time as a share of its time limit, or 1 without a feasible solution, averaged like the score. A skipped round's problems count 1, so leaving work undone never helps.
- The menu and the sub-track cards rank teams on one category or one formulation instead: the average of its released problems' scores in each team's round-best submissions, with ties broken by time used on the same problems.
- The Testing-stage baselines were generated using an extended version of the starter workflow, with execution feedback, multiple attempts and candidate selection. These baselines are unranked references.
- The overall champion and the prizes come from the Main track.

## What you see

For every instance: its score, or the message it scored 0 with. Algorithm logs, objective values and run times are not shown, since they could reveal the private instances. Test on the public instances to see your algorithm's output.
