"""Cell-type pipeline: responders, features, graph, seeds, propagation, composition.

Stages (MATLAB DeePhys CellTypeClassifier, default path):

1. ``responders.call_responders``: units whose firing rate follows a perturbation (dose
   series) — the inhibitory ground-truth candidates.
2. ``features.build_features``: harmonised waveforms and ACGs, group weights and
   normalisation into one feature matrix.
3. ``graph.knn_graph``: exact fuzzy kNN graph of the units.
4. ``seeds``: Leiden communities enriched / depleted in responders give inhibitory /
   excitatory seeds.
5. ``propagate.propagate_labels``: label propagation over the graph, P(inhibitory).
6. ``composition``: per-culture composition, confident labels; ``external``: transfer.

Shared conventions: one row per neuron, identified by ``unit_key`` = ``"<well_id>:<unit_id>"``
(segments of one sorting share their neurons); arrays are row-aligned with that order;
labels 1 = excitatory, 2 = inhibitory, NaN = unclassified; random draws use
``deephys.pipeline.rng.make_rng`` with the stage name as key.

Legacy alternative (optional, needs ``umap-learn``): ``published`` implements the
``published_2026`` method (isolation forest + supervised UMAP); ``published.published_2026()``
returns its parameters and ``published.run_published`` runs it.
"""
