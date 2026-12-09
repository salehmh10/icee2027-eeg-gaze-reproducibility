# Training-rate and epoch-budget clarification

The preserved approved v5 manuscript's Section IV-B describes training too broadly as all at a learning rate of `1e-4` and at most 500 epochs. The saved continuation/transfer reports specify a two-stage schedule. This note makes the distinction explicit without altering the approved manuscript or its hashes.

- Head adaptation uses five epochs at learning rate `1e-4`.
- Subsequent full fine-tuning uses learning rate `1e-5`.
- Synthetic-pretrained transfer allows up to 500 **full-stage** epochs plus the five head epochs, hence a maximum of 505 including adaptation.
- Matched real-pretrained continuation follows the corresponding realized full-stage budget, not a universal 500/505-epoch budget.

These are recorded executed settings, not new experiments or a proposed replacement result. The independent [numerical audit](../audit/NUMERICAL_AUDIT.md) traces them to original reports and configuration. All table values remain unchanged and pass the saved-record checks.

For a future author-approved manuscript revision, describe ordinary predictor training and transfer/continuation separately, and use the exact stage-specific settings above. Preserve v5 as the prior approved delivery and record new hashes for a revised source. This public repository does not silently revise research code, experimental settings or the approved PDF.
