---
name: network-viz
description: Build, update or check the interactive HTML page that explains the Fibonacci Neural SDE. It is an animated diagram that runs trained weights in the browser, where clicking a component such as the gate, an expert, the encoder or the learned correlation shows its math, sizes, code and known issues. Use when asked to visualise, draw, animate or explain the network or architecture, or after the model code changes.
---

# Network page

The page is one offline file: `visualizations/neural-sde.html` in `fibo-agent-platform`. It opens in any browser. If the user only wants to see the network, give them that file and stop.

**What it offers**
- Two views: the single-asset model and the portfolio model.
- Click a part for its values right now, equations, sizes, known issues and code.
- "Walk through" plays the steps in order. "Roll out 60 days" feeds the model its own output.
- Sliders for position, momentum, volatility and gate temperature. A choice of trained gates, and switches for context and correlation.

The price paths are generated in the browser. No market data is in the page. **The trained weights are**, so publishing the file publishes them.

## Files

| Path | Content |
|---|---|
| `components.json` | All explanations, formulas, sizes, code references. **Most changes belong here** |
| `app/model.js` | The model in JavaScript, no drawing |
| `app/single.js`, `app/joint.js`, `app/scene.js` | The two diagrams and their drawing helpers |
| `app/main.js`, `app/details.js`, `app/style.css`, `app/template.html` | Controls and page state, details panel, looks |
| `data/checkpoints.json`, `data/models.json` | Which checkpoints to use, and their exported weights |
| `vendor/` | GSAP, KaTeX and the font, with licences |

Never edit the built HTML by hand.

## Change something

Set `V=${CLAUDE_SKILL_DIR}` and `SDE=$(${CLAUDE_SKILL_DIR}/../../scripts/workspace.sh SDE)`.

1. **Edit** `components.json` for text and formulas. For a new part, add it there, add it to `tours` if it belongs in the walkthrough, and draw it in `single.js` or `joint.js` with `part(id, …)`. In JSON, each LaTeX backslash is written twice.
2. **Check the facts** against the real code. Do this too after any change to the model:
   ```bash
   (cd "$SDE" && .venv/bin/python "$V/scripts/check_facts.py" [commit])
   ```
   Give a commit such as `origin/main` to see which code references moved. Then update the lines and `source.commit` together. Sizes come from the code checked out in `$SDE`, so check that it is the version you mean.
3. **If the model's computation changed**, update `model.js`, export again and compare with PyTorch:
   ```bash
   (cd "$SDE" && .venv/bin/python "$V/scripts/export_weights.py" --config "$V/data/checkpoints.json" \
       --out "$V/data/models.json" --cases /tmp/cases.json)
   node "$V/scripts/parity.mjs" "$V/data/models.json" /tmp/cases.json
   ```
4. **Build:** `python3 "$V/scripts/build.py"`
5. **Test** in a headless browser. It clicks every part, moves every slider, runs the walkthrough and rollout, and looks for errors and overlapping labels. Setup is at the top of the script:
   ```bash
   NODE_PATH=<scratch>/node_modules node "$V/scripts/test_page.mjs" <page.html> <screenshot folder>
   ```
   Look at the screenshots yourself.

Commit the built HTML and `vendor/` separately from source changes. They are exempt from the 200-line limit.

## Checkpoints

The export needs the checkpoints, which are not in git. The portfolio one trains in under a minute:

```bash
$PY experiments/neural_SDE/train_neural_SDE_multi.py --trainer_cfg exp3_full --seed 42 --run-name viz_joint \
    --start-date 2014-12-31 --end-date 2017-12-31 --issue-ids 00666901 00882301 01239501 01268901
```

Loading a checkpoint runs code from the file, so only use the team's own.

## Content rules

- Plain words first, then the formula, then the code. One idea per sentence.
- State what evaluation showed, also when it is unflattering. The gate does not detect events, and the page says so.
- Expert colours are fixed: Bounce blue, Break orange, Hover green. Always show the name too.
- Keep co-authors' names and unpublished results out. The repo is public.
