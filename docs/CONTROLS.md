# Controls

## Editor

| Action | Input |
| --- | --- |
| Add joint / bone / muscle | Select the tool, click the canvas |
| Move / delete / select | Select the tool, click or drag |
| Multi-select | Drag a rectangle with SELECT |
| Pan | Middle-drag or right-drag |
| Zoom | Mouse wheel (0.5x-3x) |
| Reset view | `Ctrl+0` |
| Toggle grid | `G` |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Save / load | Top buttons |
| Evolve | Bottom-right button |

The MOVE tool shows a transform gizmo for scale and rotation handles after a
click. SKIN opens the decoration palette.

## Onboarding

`N` next, `S` or `Esc` skip, `H` help.

## Simulation

- Speed dial: `1x`, `2x`, `5x`, `10x`, `20x`, `50x`, `100x` or `[` / `]`.
- Pause: the pause button in the bottom bar; the pause menu has Simulation,
  Neural Network, General and EXPERIMENTAL tabs.
- Visibility: show muscles, contraction, hidden-creature opacity and grid.
- Back, Save, Gallery and best-generation controls are in the bottom/top bars.

## Settings

- **Simulation**: population, simulation time, task, keep-best, batches,
  selection/recombination/mutation, mutation rate, ground friction, reset.
- **Neural Network**: layer count and nodes per layer (editor only).
- **General**: window mode, credits, version, original-game link, Impressum,
  quit.
- **EXPERIMENTAL**: muscle-strength evolution, vibration filter, activation
  function, stateless Sigmoid, sensor scaling and weight initialization.

Defaults match Evolution 4.0.5. Experimental options are opt-in and do not
change default saves or the default hot path.
