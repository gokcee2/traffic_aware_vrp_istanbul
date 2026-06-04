# Istanbul-specific constants.

# ── Reference points (latitude, longitude) ───────────────────────
TAKSIM     = (41.0369, 28.9850)  # Taksim Square
KADIKOY    = (40.9906, 29.0239)  # Kadıköy
BOGAZICI_N = (41.0882, 29.0560)  # Bosphorus Bridge (15 July Martyrs)
BOGAZICI_S = (41.0773, 29.0500)  # Fatih Sultan Mehmet Bridge

# ── Asian/European side threshold ───────────────────────────────
ASIAN_SIDE_LON_THRESHOLD = 29.05
# Longitude > 29.05 → Asian side

# ── Distance rings from city center ────────────────────────────────────
DIST_RING_BINS   = [0, 5, 10, 20, 35, 999]
DIST_RING_LABELS = [0, 1, 2, 3, 4]
# 0=0-5km  1=5-10km  2=10-20km  3=20-35km  4=35km+

# ── Temporal split points ──────────────────────────────────────────
SPLIT_VAL_START  = "2024-10-01"  # Train end / Val start
SPLIT_TEST_START = "2024-12-01"  # Val end / Test start

# ── Hour groups ─────────────────────────────────────────────────────
RUSH_HOURS  = [7, 8, 9, 16, 17, 18]  # Peak hours
NIGHT_HOURS = [2, 3, 4]              # Free-flow hours

# ── Default speed limits by road type (km/h) ──────────────────────────
DEFAULT_SPEED = {1: 110, 2: 90, 3: 70, 4: 60, 5: 50, 6: 40}

# ── Valid speed ranges by road type ────────────────────────────────────
SPEED_RANGE = {
    1: (80,  120),
    2: (60,  110),
    3: (40,   90),
    4: (30,   70),
    5: (20,   60),
    6: (10,   60),
}

# ── Allowed ranges for proxy speed calculation ─────────────────────────────
PROXY_RANGE = {
    1: (80,  130),
    2: (60,  110),
    3: (40,   95),
    4: (30,   75),
    5: (20,   65),
    6: (10,   65),
}

# ── Road type codes ──────────────────────────────────────────────────────────
ROAD_TYPE_MAP = {
    'motorway':       1,
    'motorway_link':  1,
    'trunk':          2,
    'trunk_link':     2,
    'primary':        3,
    'primary_link':   3,
    'secondary':      4,
    'secondary_link': 4,
    'tertiary':       5,
    'tertiary_link':  5,
}
# Anything not in the list → 6 (residential, unclassified, etc.)