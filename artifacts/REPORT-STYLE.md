## Public report style

Use `notebook-report.css` for light report framing. Lead with a question and
the observed result; use a native disclosure for conditions, method, and
limits, followed by links to the actual evidence and interactive figures. The
plotting canvases may retain a dark interior where their original palettes need
it. The local JSON and embedded calculation data remain the sources for
interactive plots; the introduction does not calculate or override a verdict.

The seven generated validation pages take their introductions from the
matching study cards in `index.html`. To update the generated HTML after a
card or template edit, run
`python3 -I artifacts/visual-validation/build_visualizers.py` from the repo
root. Development sheets dated 2026-11-30 preserve their historical statuses,
including provisional and failed checks; consult the linked PRs for current
status. Loading a different JSON into a visual validation report hides the
published study introduction so it cannot be mistaken for the loaded result.
