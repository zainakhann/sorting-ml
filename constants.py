"""
Shared constants for the Sorting Ceremony ML pipeline.
Single source of truth for trait names and house archetype definitions —
both generate_data.py and train_model.py import from here so the data
generation and the frontend's fallback scorer never drift apart.
"""

# The 6 personality dimensions the whole system scores against.
# Order matters — it's used as the fixed feature vector order everywhere.
TRAITS = ['courage', 'curiosity', 'ambition', 'loyalty', 'wisdom', 'empathy']

HOUSES = ['Gryffindor', 'Ravenclaw', 'Hufflepuff', 'Slytherin']

# Weight per trait, per house — how strongly that trait pulls toward
# this house. Roughly in [-0.1, 1.0]. These are hand-designed based on
# each house's defining traits, not learned from anything — they're
# the "ground truth" the synthetic data gets generated around.
HOUSE_WEIGHTS = {
    'Gryffindor': {'courage': 1.0, 'ambition': 0.4, 'curiosity': 0.1, 'loyalty': 0.2, 'wisdom': -0.1, 'empathy': 0.2},
    'Ravenclaw':  {'curiosity': 1.0, 'wisdom': 0.7, 'courage': 0.1, 'ambition': 0.1, 'loyalty': -0.1, 'empathy': 0.2},
    'Hufflepuff': {'loyalty': 1.0, 'empathy': 0.6, 'courage': 0.2, 'wisdom': 0.2, 'curiosity': -0.1, 'ambition': 0.0},
    'Slytherin':  {'ambition': 1.0, 'courage': 0.3, 'wisdom': 0.2, 'curiosity': 0.3, 'loyalty': -0.1, 'empathy': -0.1},
}

# Data generation tuning — how weights get turned into actual trait values.
SCALE = 6.0        # spreads weights (roughly -0.1 to 1.0) into a 0-10-ish range
BASE_OFFSET = 3.0   # keeps low/negative-weight traits from collapsing to 0
NOISE_STD = 1.3     # per-trait gaussian noise for "pure" archetype samples