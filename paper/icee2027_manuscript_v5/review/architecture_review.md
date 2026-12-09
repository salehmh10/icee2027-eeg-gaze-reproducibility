# Independent Figure 1 review

Date: 2026-12-09  
Reviewer role: scientific and visual audit  
Decision: suitable for the requested moderately detailed scientific overview; no required corrections.

## Evidence inspected

- The rendered figures/architecture.png, including all arrowheads, the feedback junction, the spectral and memory insets, and the lower sampling/output area.
- make_architecture.py, review/architecture_geometry.json, and the Figure 1 caption in main.tex.
- Read-only source/configuration evidence in configs/c_generator_g8_training_v1.json, src/eeg_gaze/c_generator_g8_model.py, src/eeg_gaze/c_generator_g6_model.py, and src/eeg_gaze/c_generator_g5_model.py.

## Scientific consistency

The six axial blocks, six attention heads, 25-sample patches, embedding width 192, spectral reads at blocks 2/4/6, and 32-by-128 memory after block 3 agree with the saved model configuration. Temporal and channel attention are correctly distinguished. The memory inset describes an insertion point inside the backbone, rather than a serial stage after all six blocks. Its state is recreated at each velocity evaluation; the footer and caption correctly disclose this.

The overlap decoder predicts velocity, and the separate sampling box updates the EEG state with 100 explicit Euler steps. The step size 0.01 and time t_k=k/100 are consistent. Gaze and participant identity remain fixed, while flow time varies. The final output is inverse-normalized and represents 128 channels at 500 Hz for one second. The caption identifies the displayed waveforms as schematic.

## Layout and routing

Visual inspection found the three-line memory label contained within its inset. Labels are readable, and the figure preserves the compact layout without presenting the two annotations as extra serial processing nodes. Conditioning arrows terminate at separate ports on the core. The state-return arrow terminates at the junction dot; the decoder arrow reaches the Euler box; the final-output arrow reaches the EEG box.

An independent intersection check of the saved geometry covered 9 processing/input/output obstacles, 10 routed edges, and 17 orthogonal line segments. Results: zero box-interior intrusions, zero proper crossings between different routed edges, zero arrow/text intersections, and zero overlapping text bounding boxes. The model enclosure and the two explanatory inset boxes were treated as scopes/annotations, consistent with the intended notation.

This review changed only this review file. No research code was edited, and no experiments were executed.
