# Research protocol

## Hypotheses

H1: Hybrid models develop sparse retrieval specialization in a subset of attention layers or heads.

H2: GDN can contribute to the formation of useful attention-cache representations even if its historical state is dispensable at readout.

H3: Selective long-range attention retention reduces cache memory without materially reducing accuracy on a defined evaluation distribution.

## Controlled comparisons

Train attention-only, GDN-only and hybrid models with matched tokenizer, data order, parameter budget and evaluation tasks. Report both token-matched and compute-matched comparisons because architecture costs differ. Use multiple random seeds and save checkpoints indexed by training tokens and optimizer steps.

## Interventions

- Reset recurrent state before prefill versus after prefill.
- Restrict long-range attention globally or per layer; test necessity and sufficiency separately.
- Ablate individual heads and use matched random controls.
- Patch correct versus corrupted activations and cache entries to test causal pathways.
- Test PIN recall at multiple context lengths, positions, distractor counts and formats, then test unrelated language and reasoning tasks.
- Track retrieval success, exact-match accuracy, correct-token log probability, validation loss and cache memory.

Validate intervention semantics against an independent reference before interpreting results. Distinguish bypassing a layer from masking its attention history. Record prompt templates, seeds and tokenization. Avoid selecting and evaluating important layers on the same trials; reserve a held-out test set and report uncertainty.

## Training checkpoint study

At each checkpoint, estimate the causal effect of layer/head interventions and compare with intact performance. Test whether specialization is stable across random seeds and architectures. A failure to replicate is a useful result. Publish raw per-trial records and configuration metadata where data licensing allows.
