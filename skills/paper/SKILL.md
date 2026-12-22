---
name: paper
description: Write, edit, compile and sync the active research paper in fibo-research-overleaf (LaTeX, ACM format), tasks P1-P7. Covers the paper's structure, the mapping between its notation and the code, rules for reporting results, tables and figures, known LaTeX errors, and syncing with Overleaf. Use for any change to main.tex, mybib.bib or paper figures, when turning results into text, and when checking whether the paper matches the code. Not for the finished course report in fibo-overleaf, which is only a source.
---

# The research paper

The active paper is `PAPER` in `fibo:workspace`: `main.tex`, `mybib.bib`, `images/`. The course report (`COURSE_REPORT`) is finished. You may read it for earlier results and wording, but never edit it.

## 1. Workflow

```bash
O=${CLAUDE_SKILL_DIR}/../git-flow/scripts/overleaf.sh
bash $O pull                                      # 1. co-authors edit live, always start here
# 2. edit main.tex: only the lines you need
bash ${CLAUDE_SKILL_DIR}/scripts/compile.sh       # 3. compiles outside the project folder
git diff                                          # 4. read your change, then commit
bash $O push                                      # 5. only after the user agreed to this push
```

- Your change must not add errors. The paper does not compile cleanly today; see [references/latex-issues.md](references/latex-issues.md).
- Blue text (`\textcolor{blue}`, `\color{blue}`) is instructions from co-authors. Leave it until its content is written, and ask before removing it.
- Do not rewrite a co-author's section to improve the style. Suggest it to the user.
- Keep one sentence per line in new text, so that parallel edits merge.
- Add no LaTeX packages without checking that they work with `acmart`.

## 2. Structure and tasks

| Section | Label | Task | Skill for the content |
|---|---|---|---|
| Interpretable Gating Network | `sec:enhanced_gating` | P1 | `fibo:sde-gating` |
| Joint Multi-Asset Neural SDE | `sec:multi_asset_nsde` | P1 | `fibo:joint-model` |
| Experimental Setup | | P1 | `fibo:experiment-protocol` |
| Gating interpretability | `sec:Gating_interpretability` | P2 | `fibo:sde-gating` |
| Statistical fidelity | `sec:Statistical_fidelity` | P3 | `fibo:stat-fidelity` |
| Financial utility | `sec:Financial_utility` | P4 | `fibo:fin-utility` |
| Tables, figures | | P5 | `fibo:workspace` for sources |

Abstract, introduction, related work and conclusion are empty or stubs.

**The method section must match the code.** Before changing an equation, read [references/notation.md](references/notation.md) and the code it points to. If paper and code differ, tell the user which one you think is wrong instead of quietly changing either.

## 3. Reporting results

- **Every number comes from a run with a manifest** (`fibo:experiment-protocol` §6). Put its path in a comment on the line above: `% source: workspace/neural_SDE/exp/run/summary.csv, commit abc1234`. Without a source, write `\textcolor{red}{TBD}`. Never estimate.
- Give the spread and the number of seeds, stocks and real windows with each result.
- Say whether it is in-sample or held-out. Most existing results are in-sample.
- Compare with the strongest baseline, usually the GBM, not only with Vasicek.
- Negative results are part of the story. The title asks whether experts mean what they learn; so far the held-out answer is **no**, and the text must say so.
- For the joint model use the numbers in the README of `fibonacci_neural_sde`, not the older ones in the course report.

**Words to be careful with**

| Avoid | Unless | Otherwise write |
|---|---|---|
| "recognises", "detects" events | held-out alignment is above chance | "routes by", "is associated with" |
| "outperforms" | the paired interval excludes 0 | "is comparable to", with the interval |
| "significant" | a test is named | give the difference |
| "realistic" | | name the property that matches |

## 4. Tables and figures

- Generate them with a script from result files. Keep the script in `fibonacci_neural_sde`, not in the paper project.
- Figures as PDF, column width 3.3 in, text at least 7 pt at final size, readable in greyscale. Put them in `images/`.
- Tables with `booktabs` (`\toprule`, no vertical lines), best value in bold only if the difference is supported, units in the header.
- Captions say what is shown, on which data, and the one thing to notice.

## 5. Citations

Entries live in `mybib.bib`. Check title, authors, year and DOI against the publisher or arXiv before adding one. `references/literature.md` in `fibo:sde-gating` has candidates; entries marked † there are unverified. No `\cite` exists in the text yet.

## 6. Handing over

Report what changed by section, the compile result, numbers added with their sources, everything left as TBD, and any mismatch between paper and code.
