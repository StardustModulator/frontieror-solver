# Same distance, different verdict

**Input:** The public FrontierOR `cordeau2006/tiny_instance` dial-a-ride example has 16 riders and 2 vehicles. Vehicle 0 may start at 89.883841 or later, within its depot window.

**Operation → output:** The solver chose 89.883841. The checker accepted the schedule; independently summing the route legs gives 313.184943464 distance units. In a copy, start vehicle 0 at 88.883841 instead. No leg changes, so distance stays the same. The checker now rejects the schedule under constraint 11, the time window.

**Why a judge cares:** Distance only ranks valid schedules. A public-case rejection can prevent the remaining cases for that problem from running. Check the JSON `feasible` field; both checker processes exited 0.

**Limit:** This is a local practice instance, not evidence of private-instance performance.

**Predict:** If we restore only the original departure, must the route get longer to pass? **Answer:** No. That restores the accepted control exactly; no stop moved.
