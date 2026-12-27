# Approach 3 brief

Final, approved by the user on 2026-12-15.

## How it reaches the agent

- The Autofit context is Approach 2's context word for word (588 characters, in `../02_autofit_plain/setup.md`). Every other setting is Approach 2's too.
- The brief is sent once as a steering message right after the session starts, while the baseline runs, so the agent reads it before its first experiment. The only difference from Approach 2 is this one message.
- The text sent, word for word: `brief_message.txt` (2,955 characters).

## Sources

- `analysis/findings.md`: every number traces to a script in `analysis/` (run locally on the shared 2 folds, no TabPFN calls).
- The user's own checks (`../../brief.txt`).
- Approach 2's session 9b0b20, in its own labeled section: its scores, the `original` lookup pitfall, and its untried ideas. So Approach 3 had one round of feedback from Approach 2; the notebook says so.
- Not used: Approach 1's `insights.md`.

## Left out on purpose

- `original` rows as extra training rows: it would change the data file, and the setup would no longer match Approach 2's.

## Notes

- The brief tells the agent to keep `N_ESTIMATORS=4`, as in Approach 2. More estimators would likely cost more TabPFN tokens per experiment; not checked.
- Autofit names the experiment the agent runs right after a steering message with a `user_` prefix.
