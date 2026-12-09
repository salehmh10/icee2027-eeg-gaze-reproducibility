# Independent architecture routing review

Reviewed the actual rendered `figures/architecture.png` at 2000-pixel width, `make_architecture.py`, and `review/architecture_geometry.json`. This review includes visual inspection; it is not based only on source metadata.

**Disposition: pass. No remaining material arrow-placement, crossing, continuity, or scientific-interpretation issue found.**

## Visual and geometric findings

- The two panels clearly separate the signal-level Euler loop from one evaluation of the velocity network. The sampler return enters the current-state box and is separated from Gaussian initialization and final output.
- All arrows visibly meet their intended box boundaries or the residual-addition node. Elbows are continuous. The final Euler output is marked `k = 99`, consistent with 100 forward updates.
- The full-window FFT receives the unpatched current signal at an explicit junction. Its upper distribution line reaches only axial blocks 2, 4, and 6. Filled dots distinguish its true branches; no spectral path crosses a memory path.
- The memory read path starts at an explicit junction after block 3. The main stream bypasses memory, and the gated write rejoins at the plus node before block 4. Both memory paths remain in a separate lower lane.
- The conditioning inset is explicitly scoped to every axial block, so it no longer contains arrows ending at an unlabeled enclosure border. Time plus identity, gaze tokens, and spatial bias remain distinct.
- The main token stream, spectral route, and memory route are readable without overlapping labels, boxes, or arrowheads. Colors support the labels and are not the sole way to identify branches.

An independent calculation over the exported coordinates examined **20 box obstacles, 24 directed/undirected edges, and 33 orthogonal segments**. It found **zero segments entering a box interior** and **zero proper interior crossings between distinct edges**. Intended endpoint junctions and the spectral distribution branches are excluded from the crossing count and were checked visually.

## Scientific fidelity

The revised image retains six axial blocks, width 192 and six heads, 128 channels by 20 temporal tokens, 25-sample patches, the shared FFT route to blocks 2/4/6, 32 memory tokens of width 128 after block 3, an explicit residual sum, sample-local memory recreation, separate time/identity and gaze conditioning, velocity output of size 128 by 500, and 100 forward Euler steps with fixed gaze/identity. No scientific regression from the audited v3 topology was identified.

The waveform sketches are illustrative; their schematic status should remain in the caption. The image review does not establish empirical waveform fidelity.

No research code, figure source, or manuscript text was changed during this review.
