# Known problems in `main.tex`

At `e925fb4`, 2026-12-22. Line numbers move when co-authors edit. Fix these only when asked, then delete the row. With the fixes for lines 4, 6-7, 881 and 940 the paper compiles without errors (tested on a copy).

| Where | Problem | Fix |
|---|---|---|
| 6-7 | Loads both `algorithmic` and `algpseudocode`. They define the same commands, which causes the errors at 378-409 and 837-879 | Remove `\usepackage{algorithmic}` |
| 4 | `amssymb` clashes with `acmart`: "Command `\Bbbk` already defined" | Load only `amsmath`; `acmart` already provides the symbols |
| 881 | A stray code fence (three backticks) is printed after the second algorithm | Delete the line |
| 940 | `\abs` is not defined | `\DeclarePairedDelimiter\abs{\lvert}{\rvert}` in the preamble (`mathtools` is loaded) |
| 15, 25 | `\title` twice; the first, "Mi", is a leftover | Delete line 15 |
| 829 | `alg:multi_asset_training` reported as undefined | Disappears once the errors above are fixed |
| "introduced in the previous section" | The gating section refers to a description of the base model that the paper does not contain | Needs a new subsection on the base model |
| 915 | Lists Chronos as a baseline; the TODO does not | Ask the team |
| `sec:Financial_utility` | Describes hedging, then a separate strategy comparison, without linking them | Ask the team |
