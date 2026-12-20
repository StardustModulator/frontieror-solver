# Why a list may not preserve a stream

A streaming reader can yield the same dictionary twice, changing its contents between yields. `list(stream)` stores references, not independent copies of the values.

## Prediction exercise

A reader yields `large_instance_5` and then `large_instance_3` using one dictionary. Before reading the measurements, predict which ID the guard will flag. What changes if you reverse the order? What if you copy the dictionary at each yield?

## Input → process → output

- **Input:** two distinct IDs from the saved Barnhart practice order, streamed through one reusable row.
- **Process:** the guard collects both references before checking IDs. Changing the second ID also changes what the first reference shows.
- **Output:** the debugger showed two references to the same row holding `large_instance_3`. The guard rejected 3; reversing the order made it reject 5. Neither stream reached the delegate.

## Check against the controls

Copying at yield preserved both IDs in order and reached the delegate spy once in each order. A true duplicate in two separate dictionaries was still rejected. This separates the snapshot issue from the string comparison. Copying **after** collecting references is too late: the first value is already gone.

This is a guard test, not a new ranking or score. See `RESULT.md` for the measured cases.

Template: Claude Code `claude-opus-5-5`, medium. Measurements and verification: Sylvie.
