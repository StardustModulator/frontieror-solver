# LEARN — contradiction gates in offline evaluation

## Input → process → output
- **Input:** a reviewed adapter module, a read-only root, three context strings, and one or more labels. Each label loads to `(label, opaque bytes, dict)` with an `eval` list of rows.
- **Process (per label, independently):**
  1. Load the label and card the clean input. Expect `MATCH PASS` with a numeric mean.
  2. Find the first row with a numeric score. Confirm it is `feasible` with no violations.
  3. On a deep copy, set only that row's `violations` to `["hard capacity exceeded"]`. Card it. This is the contradiction.
  4. Also set that row's status to `infeasible`. Card it again and expect `MATCH FAIL null`. This is the negative control.
  5. Replay the original input and confirm the card still equals the clean card.
- **Output:** one JSON line per label with the changed row index and three verdicts: `contradiction`, `negative_control`, `replay`. Exit codes:
  - 0: all contradictions rejected;
  - 1: at least one contradiction did not give `MATCH FAIL null`;
  - 2: a control broke.

## Key idea
Don't trust a summary label over the evidence it should summarise. When they disagree, withhold the number and say why.

## Prediction exercise
Before running, write down your prediction for an adapter that decides feasibility from `status` alone:
- the `contradiction` verdict;
- the `negative_control` verdict;
- the exit code.

Then compare your prediction with the observed `not_rejected`, `ok`, exit 1 across all six cases from the first command in `RESULT.md`. Note any surprise, and what it says about how the adapter reads each field.
