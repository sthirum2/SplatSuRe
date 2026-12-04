"""Isolated experiment; no independently inspected whiteboard photo.

Reported whiteboard support comes only from the user's supplied equations.
LR L1/SSIM weighting is our experimental hypothesis.
"""
RULE = "identity-of-original-W1"
ARMS = {
    "A": "original current SR map; unweighted LR",
    "B": "native cumulative SR average; unweighted LR",
    "C": "native cumulative SR average; previous native average complement for LR",
}
METHOD = {
    "version": 3,
    "native_average": (
        "nearest each ORIGINAL W1..Ws to original Ws native grid; "
        "float64 equal mean; cast to original Ws dtype"
    ),
    "stage1_rule": RULE,
    "sr": "resize selected native map to authenticated actual SR loss grid",
    "lr": (
        "ones for Stage 1 and arms A/B; arm C at s>1: "
        "resize(1-native A_(s-1), authenticated actual LR loss grid)"
    ),
    "attachment": "validated saved tensors; device transfer and clone only",
    "reduction": "unnormalized arithmetic means; production SSIM similarity offset",
    "arms": ARMS,
}
SCIENCE = {
    "photo_independently_inspected": False,
    "source": "user-supplied whiteboard equations",
    "whiteboard_supported": [
        "equal cumulative averaging of original maps",
        "reject recursive averaging of previous averages",
        "current cumulative SR and previous complementary terms",
    ],
    "experimental_hypotheses": [
        "apply complementary term to LR supervision",
        "weight both LR L1 and LR SSIM",
    ],
    "requires_pranav_confirmation": [
        "precise interpretation of complementary RGB expressions",
        "exact LR loss and SSIM objective",
        "interpolation, grids, and numerical conventions",
    ],
}

