# Overview

> How the challenge works, for both tracks.

Source: <https://frontieror-challenge.com/docs>

> Our white paper, [The FrontierOR Challenge: Agentic Algorithm Design for Operations Research](https://arxiv.org/abs/2611.26171), introduces the motivation, competition format, datasets, and evaluation methodology of the FrontierOR Challenge. We recommend reading it for an overview of the challenge before exploring the detailed documentation below. If you use or build upon the challenge or its evaluation framework in your research, please cite this white paper.

Each stage publishes a set of optimization problems. Your team's agentic workflow designs an algorithm for each one, you submit them, and a leaderboard per track ranks the teams. You may improve the workflow but not edit its algorithms by hand. [Getting started](https://frontieror-challenge.com/getting-started) is the short version; these pages cover the details.

## Tracks at a glance

|              | Main                                                      | Self-hosted                               |
| ------------ | --------------------------------------------------------- | ----------------------------------------- |
| You submit   | Algorithm code, one folder per problem                    | Solutions, uploaded within a time window  |
| Runs on      | Our sandbox: 2 vCPU, 4 GB, no network                     | Your own machines                         |
| Dependencies | Open-source only                                          | Anything, including commercial solvers    |
| Scored on    | The Main track's private instances                        | The Self-hosted track's private instances |
| Leaderboard  | Its own; the champion and the prizes come from this track | Its own                                   |

Start with the Main track's [Submission flow](https://frontieror-challenge.com/docs/main/submission-flow) or the Self-hosted track's [Submission flow](https://frontieror-challenge.com/docs/self-hosted/submission-flow).

## Stages

- **Stage 1: Qualification** runs from 4 January 2027, 00:00 EST, to 31 January 2027, 23:59 EST, and releases its problems in 4 weekly rounds. Teams build algorithms for the published problems and climb the leaderboard.
- **Qualification for Stage 2:** finalists are selected separately in each track from the final Stage 1 ranking over all 60 problems, by score, then by time used, once eligible submissions are evaluated and eligibility checked. The number of finalist places per track is announced when Stage 1 ends. Teams tied on both at the cutoff all advance, even if that adds finalists.
- **Stage 2: Final**, 8 to 14 February 2027, brings new problems outside the published benchmark, with unseen instances. Main-track finalists submit their algorithm code and the source code of the agentic framework that produced it; Self-hosted finalists submit solution files only. The final ranking is decided on private final instances. The Stage 2 rules, with the exact deadlines, formats and verification, are published on 1 February 2027, when Stage 1 ends.

The dates are on the [timeline](https://frontieror-challenge.com/#timeline). A round's problems stay hidden until it opens; from then on they are listed on the [problems page](https://frontieror-challenge.com/problems).

## Rounds

Stage 1 releases 15 problems a week in 4 rounds. Each round opens on a Monday at 00:00 EST and is open for exactly 7 days, then closes as the next one opens.

- A submission covers only the open round's problems. A Main-track submission must be accepted before the round closes; its evaluation may finish afterwards. A Self-hosted upload must meet its instance's deadline, the submission window's and the round's.
- The leaderboard has one stage score per team: its best submission in each round, averaged over every problem released so far. A round the team skipped counts 0.
- The open round counts from the day it opens, so a team that has not submitted to it yet scores 0 on its problems until it does.

## Teams

- You take part as a team, even a team of one. Create one on the dashboard, or accept an invitation.
- Registration and team formation close on 27 December 2026, 23:59 EST. After that no account or team can be created, and no invitation sent or accepted. Members can still leave.
- You can be on one team at a time.
- A team name is 3 to 40 characters and unique; the description is up to 200 characters.
- The owner invites registered users by email, with up to 5 invitations pending. Accepting one cancels your other invitations.
- Members can leave. The owner can hand ownership to another member, and can delete the team while alone in it and before it has submitted.

## Choosing a track

You pick the track when you create the team, and the owner can change it until registration closes on 27 December 2026, 23:59 EST. From then on it is locked for the rest of the competition.

## Daily submissions

Each team has one submission per day, 4 during the testing stage, reset at 00:00 EST. What counts:

- **Main:** every submission that passes the upload checks, including ones that later fail. A refused upload does not count.
- **Self-hosted:** opening a submission, whether or not you upload anything.

If a submission fails on our side, the organizers may return its slot, so you can submit again that day.

Your best completed submission in each round is the one that counts on the leaderboard.
