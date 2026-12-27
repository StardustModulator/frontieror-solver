# Handoff contract

A brief is `<role>.md` with the exact text of ../NORTH_STAR.md first, then role, hypothesis, investigation, constraints and acceptance criteria. Each role is a specialty of persistent peer B. Use a fresh brief version when a hypothesis changes.

The controller saves each valid final JSON reply as `turn-NNNN-A.json` or `turn-NNNN-B.json`. Use exactly six keys. Each value is a nonempty list of short strings.

| Key | Required content |
|---|---|
| findings | Observations and hypotheses clearly distinguished |
| evidence | File, function or test plus reproducible observation |
| critique | Strongest counterexample, confounder or uncertainty |
| upgrades | Concrete changes to harness, note, prompt or coordination |
| checks | Commands, counts and checks deferred |
| next_action | Owner, falsifiable prediction and rejection criterion |

The controller appends a pointer to ../DIALOGUE.md. Each peer reviews the other's evidence and may implement justified upgrades on its own turn. Never forward raw logs, credentials, local private paths or held-out names. Use bucket and role descriptions only. Replies are for peers, never solver input.
