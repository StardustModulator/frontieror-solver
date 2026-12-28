"""Alternate persistent Codex peers A and B for a bounded number of rounds.

Each turn reads strategist/GOAL.md through the shared prompt builder, so both
sessions keep the continuous winning goal in front of them.
"""

import subprocess

if __package__:
    from .orchestrate_specialist import goal_text, handoff, parser
else:
    from orchestrate_specialist import goal_text, handoff, parser


def main(argv=None):
    p = parser()
    p.add_argument("--turns", type=int, default=None, help="Alias for --rounds (legacy).")
    p.add_argument("--rounds", type=int, default=None, help="Number of alternating peer turns.")
    args = p.parse_args(argv)
    rounds = args.rounds if args.rounds is not None else args.turns
    if rounds is None:
        rounds = 1
    if rounds < 1:
        p.error("--rounds must be >= 1")
    try:
        goal_text()  # fail closed if the continuous goal is missing
        for _ in range(rounds if args.launch else 1):
            handoff(args.role, launch=args.launch, override=args.override_wave_guard)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
