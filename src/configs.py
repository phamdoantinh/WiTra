"""Model configurations of the paper. Each entry lists only what differs from WiTra.

readout         three task tokens or one shared token
conditioning    input of the coordinate head: predicted floor probabilities with
                gradient (attached), without gradient (detached), the constant
                1/F (uniform) or no floor input (none)
loss_weighting  uncertainty weighting (uw) or equal weights (equal)
tokens          one token per retained AP (dense) or per detected AP (sparse)
ap_masking      training augmentation: set masked APs to zero (zero) or delete
                their tokens (remove, sparse only)
projection      optional gradient projection (pcgrad)
"""
WITRA = {"readout": "three", "conditioning": "attached", "loss_weighting": "uw",
         "tokens": "dense", "ap_masking": "zero", "projection": "none"}
CONFIGS = {name: {**WITRA, **change} for name, change in {
    "WiTra": {},
    "C": {"conditioning": "detached"},
    "D": {"conditioning": "uniform"},
    "E": {"readout": "single", "conditioning": "none", "loss_weighting": "equal"},
    "E_UW": {"readout": "single", "conditioning": "none"},
    "E_CONST": {"readout": "single", "conditioning": "uniform", "loss_weighting": "equal"},
    "F": {"loss_weighting": "equal"},
    "G": {"readout": "single"},
    "H": {"readout": "single", "loss_weighting": "equal"},
    "S": {"tokens": "sparse"},
    "SR": {"tokens": "sparse", "ap_masking": "remove"},
    "PCGRAD": {"projection": "pcgrad"},
}.items()}
