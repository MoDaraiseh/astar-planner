---
name: refresh-benchmarks
description: Re-run scripts/benchmark.py and update every place its numbers are quoted (docs/BENCHMARKS.md, the README excerpt, CHANGELOG claims) so they agree. Use when an algorithm change could move node counts, costs or runtimes, or when asked to update benchmark results.
---

# Refresh benchmark numbers

Node counts and costs are deterministic; runtimes are machine-dependent and only
need to be plausible.

1. Run `python scripts/benchmark.py` (8-connected, all sections). It takes about a
   minute. Keep the full output.
2. Replace the code block in `docs/BENCHMARKS.md` with the new output, then reread
   the "What the results show" bullets and fix any claim the numbers no longer
   support (ratios such as "1.6–3.7× fewer", percentages, orderings).
3. Update the README "Benchmarks (excerpt)" table (warehouse rows) and the D* Lite
   sentence under it.
4. Search for other quoted figures: `grep -rn "expanded\|× fewer\|% \(shorter\|longer\)" README.md docs CHANGELOG.md`.
5. Run the `verify` skill. `tests/test_benchmark_numbers.py` recomputes every
   deterministic number in docs/BENCHMARKS.md, the README excerpt and the D* Lite
   ratio claim, and `tests/test_docs.py` re-checks every `print(...)  # expected`
   line. Runtimes are not checked: keep them from a real run.

Never edit numbers by hand without re-running: every figure in the docs must come
from a real run.
