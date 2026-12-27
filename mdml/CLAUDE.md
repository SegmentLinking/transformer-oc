# mdml/CLAUDE.md

Rules and guidelines for MDML.

## Rules

- Read-only commands are generally fine to run anytime, but please ask when in doubt.
- Do not run `git commit` or `git push`. Alex or a developer will handle that.
- Do not run `kubectl exec` or other commands which may write/modify, unless explicitly given consent by Alex or another developer to do that. Consent is valid for the subsequent response only. Consent is valid throughout the entire response, e.g., a command many be run multiple times to make that response.

## Guidelines

- Each step of a script’s `main` that loops over events or could take more than a few seconds prints a `[tag] key=value` line when it starts. Print the current time if there is not a meaningful `key=value` to print. Speed differs between machines (a step that takes seconds on phi3 took 15 minutes on NRP), so a silent step looks like a hang.
- When comparing results, lead with efficiency, then fake rate and duplicate rate, and report how long the track candidates are (layers and MDs), not just whether a sim track was found.
- When describing `phi` as `cos(phi)` and `sin(phi)`, always put `cos(phi)` before `sin(phi)`, for example in the columns of an array.
- Keep close-by, high-momentum tracks (jets!) front of mind: they are a fundamental challenge of ML tracking. Their MDs have nearly the same q/pT, η and φ, so clustering merges or breaks them. An average loss or efficiency hides them. Example from an early model: for track candidates with ≥ 5 layers, efficiency matches LST T5s for sim tracks at 0.9–10 GeV (0.78 vs 0.78) but not above 10 GeV (0.62 vs 0.86), and drops to 0.46 vs 0.85 if another sim track is within ΔR < 0.02. Always report performance separately for pT > 10 GeV and for sim tracks with a close neighbour (ΔR < 0.02).

