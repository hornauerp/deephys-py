"""Synthetic bursting recordings with excitatory and inhibitory units."""

import numpy as np

from deephys.ei import RecordingData


def bursting_recording(rec_id="rec", seed=0, duration=240.0, n_e=24, n_i=8, culture="c0",
                       metadata=None, i_leads=0.05):
    """Network bursts every ~4 s; E units fire at the peak, I units ``i_leads`` s earlier."""
    rng = np.random.default_rng(seed)
    onsets = np.cumsum(rng.uniform(3.0, 5.0, int(duration / 3.5)))
    onsets = onsets[onsets < duration - 2]
    trains, labels = {}, {}
    for u in range(n_e + n_i):
        inh = u >= n_e
        rate = rng.uniform(0.5, 2.0) if not inh else rng.uniform(1.0, 4.0)
        t = [rng.uniform(0, duration, rng.poisson(rate * duration))]
        for o in onsets:
            if rng.random() < 0.9:
                centre = o + 0.15 - (i_leads if inh else 0.0)
                t.append(centre + 0.04 * rng.standard_normal(rng.integers(3, 8)))
        t = np.sort(np.concatenate(t))
        t = t[(t >= 0) & (t < duration)]
        key = f"w:{u}"
        trains[key] = t
        labels[key] = 2.0 if inh else 1.0
    rec = RecordingData(rec_id, trains, duration, culture, metadata or {})
    return rec, labels, onsets
