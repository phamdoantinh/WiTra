"""Model configurations of the paper, labelled as in its ablation tables.
Each entry lists only what differs from WiTra (configuration A).

tokens          APs that receive a token: the APs detected in a scan (sparse) or
                all retained APs (dense)
ap_masking      training augmentation: delete the tokens of masked APs (remove,
                sparse only) or keep them with value zero (zero)
readout         three task tokens or one shared token
conditioning    input of the coordinate head: predicted floor probabilities with
                gradient (attached), without gradient (detached), the constant
                1/F (uniform) or no floor input (none)
loss_weighting  uncertainty weighting (uw) or equal weights (equal)
projection      optional gradient projection (pcgrad)
"""
WITRA = {"tokens": "sparse", "ap_masking": "remove", "readout": "three", "conditioning": "attached",
         "loss_weighting": "uw", "projection": "none"}
ONE_TOKEN_PER_AP = {"tokens": "dense", "ap_masking": "zero"}
CONFIGS = {name: {**WITRA, **change} for name, change in {
    "WiTra": {},
    "B": ONE_TOKEN_PER_AP,
    "C": {"ap_masking": "zero"},
    "D": {"loss_weighting": "equal"},
    "E": {"readout": "single"},
    "F": {"conditioning": "detached"},
    "G": {"conditioning": "uniform"},
    "H": {"loss_weighting": "equal", "readout": "single"},
    "I": {"loss_weighting": "equal", "readout": "single", "conditioning": "none"},
    "J": {"readout": "single", "conditioning": "none"},
    "K": {"loss_weighting": "equal", "readout": "single", "conditioning": "uniform"},
    "B_PCGRAD": {**ONE_TOKEN_PER_AP, "projection": "pcgrad"},
}.items()}
