# Shiva's steps (plain language)

The [official schedule](https://frontieror-challenge.com/) uses US Eastern time (EST).
India time (IST) is 10 hours 30 minutes ahead. These dates reflect the rules on 26 Dec 2026.

## (a) Register and form your team by Wed 30 Dec 2026, 10:29 AM IST

Registration, team formation and testing all close then (Tue 29 Dec 2026, 23:59 EST).

1. Go to https://frontieror-challenge.com and click **Register**. Sign up with your own email or Google.
2. On your dashboard, **create a team**. A team of one is fine. Choose a unique name of 3–40 characters
   that you are happy to see on the public leaderboard. Finish any invitations before the deadline.
3. Choose the **Main track**. All prizes and the overall champion come from this track. Check that the
   dashboard says Main before registration closes, when the choice locks.
4. You don't need to create an API token or share any password or token with us.

## (b) Try testing before the same deadline (optional)

- There are [8 practice problems](https://frontieror-challenge.com/problems), including `stocksim2026` and
  `wang2019_lmts`. Scores don't count. The team gets up to 4 submissions per day, resetting at 10:30 AM IST.
- Our workflow must generate the code and every revision during testing. We prepare `submission.zip` with
  `forlab pack`, check it and tell you what it covers and how it scored locally.
- You can upload it on the dashboard's **Submissions** page with the default Python 3.12 image to check
  that it works in their sandbox. We never upload without your approval.

## (c) Stage 1 Qualification runs 4–29 Jan 2027

Each Monday at **10:30 AM IST** (00:00 EST), 10 problems appear. That's 4 weekly rounds and **40 problems**
in total. Each round includes unseen problems. The organizers expect 20–40% of the total to be outside the
public collection. Practice problems won't repeat.

| Round | Opens Monday, 10:30 AM IST | Friday deadline, 23:59 EST | Same deadline in India, Saturday 10:29 AM IST |
|---|---|---|---|
| 1 | 4 Jan | 8 Jan | 9 Jan |
| 2 | 11 Jan | 15 Jan | 16 Jan |
| 3 | 18 Jan | 22 Jan | 23 Jan |
| 4 | 25 Jan | 29 Jan | 30 Jan |

- Each Monday we download the problems, have the agent write the algorithms, test them under sandbox limits
  and prepare one archive. We'll send a summary of coverage and scores. **You approve each upload.**
- Under the [21 Dec rule update](https://frontieror-challenge.com/terms), we can edit agent-generated code
  by hand for scored Stage 1 submissions. You don't need to edit code yourself.
- We can submit **once a day Monday through Friday EST, up to 5 times per round**. The day resets at
  10:30 AM IST. Unused attempts expire. Saturday morning before the cutoff in India is still Friday's slot.
- We aim to submit on Monday and improve the weakest problems through Friday. The portal must receive the
  upload by the cutoff. Evaluation can finish later. The best completed submission of the round counts.
  A skipped round scores zero and can't be made up on the weekend.

## (d) Stage 2 Final runs 8–14 Feb 2027, if we qualify

Finalists are chosen from the Stage 1 rankings. We'll summarise the detailed rules when they come out on
1 Feb 2027. Main finalists submit the algorithms and the source of the agentic workflow (this repository).
The [checkers stay private](https://frontieror-challenge.com/docs/problems). During evaluation the workflow
must run autonomously, with no manual edits or other human intervention.
