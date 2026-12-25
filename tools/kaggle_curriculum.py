"""Original, pose-labelled full-body curriculum and stable source splits."""
import hashlib
import math
import numpy as np

from tools.comic_v2 import (SHAPE_FILL_STROKE, SHAPE_STROKE, TECH_MED,
                            _normalize_styled, _poly_ellipse)

# Keep the existing checkpoint's source ID, but replace the atom-only data.
CHAR_SOURCE = "openpeeps"
POSES = ("standing", "walking", "jumping", "crouching", "running", "waving")
EXTRA_POSES = ("sitting", "pointing", "cheering", "punching")
TRAIN_POSES = POSES + EXTRA_POSES
EXPRESSIONS = ("smile", "neutral", "happy", "determined")
SKETCH_PROMPTS = ("cat", "dog", "owl", "house", "tree")
ICON_PROMPTS = ("grinning face", "sun", "red apple", "cat face", "dog face")
POSE_JOINTS = {
    "standing": ((-20, 48, -21, 66), (20, 48, 21, 66), (-11, 77, -13, 97), (11, 77, 13, 97)),
    "walking": ((-24, 44, -34, 55), (22, 45, 31, 58), (-19, 76, -31, 94), (23, 74, 33, 88)),
    "jumping": ((-24, 29, -32, 16), (24, 29, 32, 16), (-22, 75, -34, 83), (23, 67, 35, 76)),
    "crouching": ((-24, 47, -33, 52), (24, 47, 33, 52), (-28, 58, -18, 77), (28, 58, 18, 77)),
    "running": ((-26, 40, -35, 28), (22, 47, 33, 58), (-30, 68, -44, 82), (25, 68, 40, 66)),
    "waving": ((-22, 48, -23, 64), (26, 28, 31, 12), (-10, 76, -13, 97), (11, 77, 13, 97)),
    "sitting": ((-22, 48, -18, 60), (22, 48, 18, 60), (-20, 67, -23, 87), (20, 67, 23, 87)),
    "pointing": ((-21, 48, -22, 65), (28, 33, 46, 31), (-12, 76, -15, 97), (12, 76, 16, 97)),
    "cheering": ((-25, 24, -31, 8), (25, 24, 31, 8), (-18, 76, -24, 96), (18, 76, 24, 96)),
    "punching": ((-30, 44, -22, 31), (28, 34, 45, 36), (-22, 75, -34, 95), (22, 74, 30, 96)),
}


def character(identity, pose, variant=0, expression="smile"):
    """Original cartoon human rig; the same identity keeps proportions/colors across poses."""
    if pose not in POSE_JOINTS:
        raise ValueError(pose)
    rng = np.random.default_rng(identity)
    width = rng.uniform(.82, 1.18)
    head = rng.uniform(.83, 1.15)
    skin = int(rng.choice([4, 10]))
    shirt = int(rng.choice([5, 6, 7, 8, 9, 11]))
    pants = int(rng.choice([0, 2, 6, 10]))
    hair = int(rng.choice([0, 10, 11]))
    hair_style = int(rng.integers(3))
    jitter = np.random.default_rng([identity, variant, 771])
    body_y = 9 if pose == "crouching" else 7 if pose == "sitting" else 0
    hip_y = 57 + body_y
    drawing = []

    def poly(points, color, fill=True):
        p = np.asarray(points, dtype=float)
        if fill:
            p = np.vstack([p, p[0]])
        drawing.append((p, TECH_MED, SHAPE_FILL_STROKE if fill else SHAPE_STROKE, color))

    def oval(cx, cy, rx, ry, color):
        drawing.append((_poly_ellipse(cx, cy, rx, ry, n=17), TECH_MED, SHAPE_FILL_STROKE, color))

    def limb(a, b, c, radius, color):
        a, b, c = map(lambda p: np.asarray(p, float), (a, b, c))
        d1, d2 = b-a, c-b
        n1 = np.array([-d1[1], d1[0]]) / max(np.linalg.norm(d1), 1) * radius
        n2 = np.array([-d2[1], d2[0]]) / max(np.linalg.norm(d2), 1) * radius
        n = (n1+n2)/2
        poly([a+n1, b+n, c+n2, c-n2, b-n, a-n1], color)

    left_arm, right_arm, left_leg, right_leg = (np.asarray(j, float).reshape(2, 2) for j in POSE_JOINTS[pose])
    for sign, joints in ((-1, left_leg), (1, right_leg)):
        knee, foot = joints + jitter.uniform(-1.4, 1.4, (2,2))
        limb((sign*8*width, hip_y-1), knee, foot, 5.4*width, pants)
        oval(foot[0]+sign*2, foot[1]+2, 7.0*width, 3.7, 0)
    for sign, joints in ((-1, left_arm), (1, right_arm)):
        elbow, hand = joints + jitter.uniform(-1.3, 1.3, (2,2))
        limb((sign*13*width, 33+body_y), elbow, hand, 3.9*width, shirt)
        oval(*hand, 4.2*width, 4.6, skin)
    poly([(-13*width, 31+body_y), (13*width, 31+body_y), (12*width, hip_y),
          (-12*width, hip_y)], shirt)
    oval(0, 31+body_y, 4.5, 6, skin)
    oval(0, 19+body_y, 14*head, 14.5*head, skin)
    # Three original hair silhouettes, not a copied asset.
    y = 19+body_y
    h = head
    if hair_style == 0:
        poly([(-14*h,y),(-13*h,y-10*h),(-5*h,y-15*h),(5*h,y-15*h),
              (13*h,y-10*h),(14*h,y-1*h),(5*h,y-6*h),(-4*h,y-3*h),(-11*h,y-5*h)], hair)
    elif hair_style == 1:
        poly([(-14*h,y-1*h),(-13*h,y-10*h),(-6*h,y-16*h),(0,y-12*h),
              (7*h,y-16*h),(14*h,y-9*h),(14*h,y), (6*h,y-5*h),(-4*h,y-6*h)], hair)
    else:
        poly([(-14*h,y+2*h),(-14*h,y-9*h),(0,y-15*h),(14*h,y-9*h),
              (14*h,y+2*h),(10*h,y-4*h),(-10*h,y-4*h)], hair)
    for x in (-5*h, 5*h):
        poly([(x,y),(x,y+2.3*h)], 0, False)
    if expression == "neutral":
        poly([(-3*h,y+6.5*h),(3*h,y+6.5*h)], 0, False)
    elif expression == "happy":
        poly([(-4*h,y+5.8*h),(0,y+8.4*h),(4*h,y+5.8*h)], 0, False)
    elif expression == "determined":
        poly([(-7.2*h,y-2.5*h),(-2.8*h,y-1.2*h)], 0, False)
        poly([(7.2*h,y-2.5*h),(2.8*h,y-1.2*h)], 0, False)
        poly([(-3*h,y+7.2*h),(0,y+6.0*h),(3*h,y+7.2*h)], 0, False)
    else:
        poly([(-3*h,y+6*h),(0,y+7.3*h),(3*h,y+6*h)], 0, False)
    return {"id": f"rig_{identity}_{pose}_{variant}", "identity": identity,
            "label": pose, "source": CHAR_SOURCE, "styled": _normalize_styled(drawing)}


def character_batch(cycle, size, poses=POSES):
    """Each identity is drawn across poses before moving on to the next."""
    items = []
    for i in range(size):
        identity = cycle * size + i // len(poses)
        pose = poses[i % len(poses)]
        expr = EXPRESSIONS[int((identity + cycle) % len(EXPRESSIONS))] if poses is not POSES else "smile"
        items.append(character(identity, pose, cycle, expression=expr))
    return items


def character_holdout():
    # Reserved identity range, separate from the streamed training identities.
    return [character(1_000_000_000 + i, pose) for i in range(4) for pose in POSES]


def svg_holdout(item):
    # Keep an emoji's OpenMoji/Twemoji versions on the same side of the split.
    key = item[3].lower().replace("-fe0f", "")
    return item[1].lower() in ICON_PROMPTS or int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 10 == 0


def benchmark_sample(groups):
    """One stable reference per named prompt and source; don't let one label dominate."""
    samples = []
    for name, records in groups.items():
        desired = POSES if name == CHAR_SOURCE else SKETCH_PROMPTS if name == "quickdraw" else ICON_PROMPTS
        ordered = sorted(records, key=record_key)
        by_label = {r["label"]: r for r in reversed(ordered)}
        chosen = [by_label[label] for label in desired if label in by_label]
        # Missing or overly complex SVGs can be absent; use distinct reserve labels.
        for record in ordered:
            if len(chosen) >= len(desired):
                break
            if record["label"] not in {r["label"] for r in chosen}:
                chosen.append(record)
        samples.extend(chosen)
    return samples


def record_key(record):
    return record["source"], record["id"]


def dedupe(records):
    return list({record_key(r): r for r in records}.values())


def fit_tokens(record, tokenizer, max_seq):
    """Do not teach END on a truncated drawing."""
    tokens = tokenizer.encode_styled(record["styled"])
    return tokens if 0 < len(tokens) <= max_seq - 2 else None


def balanced_pick(pool, rng, character_weight=.25):
    """Balance character rigs equally with the other sources by default."""
    groups = {}
    for rec in pool:
        groups.setdefault(rec["source"], []).append(rec)
    char = groups.pop(CHAR_SOURCE, [])
    if char and (not groups or rng.random() < character_weight):
        group = char
    else:
        group = groups[sorted(groups)[int(rng.integers(len(groups)))]]
    return group[int(rng.integers(len(group)))]


def trim_replay(records, sources, per_source):
    """Keep up to `per_source` records per source using label-balanced recency."""
    per_source = max(1, int(per_source))
    kept = []
    for src in sources:
        by_label = {}
        for rec in records:
            if rec["source"] != src:
                continue
            by_label.setdefault(rec["label"], []).append(rec)
        if not by_label:
            continue
        labels = sorted(by_label)
        chosen = []
        depth = 1
        while len(chosen) < per_source:
            added = False
            for label in labels:
                bucket = by_label[label]
                if depth <= len(bucket):
                    chosen.append(bucket[-depth])
                    added = True
                    if len(chosen) >= per_source:
                        break
            if not added:
                break
            depth += 1
        kept.extend(reversed(chosen))
    return kept


def timed_lr_multiplier(step, warmup, elapsed_s, max_seconds, decay_start=0.70, min_mult=0.15,
                        half_life_steps=None, floor_mult=0.25):
    """Warm up initially, decay gently across global steps, and cosine-decay at session end."""
    warm = min(1.0, (step + 1) / max(1, warmup))
    global_mult = 1.0
    if half_life_steps and half_life_steps > 0:
        global_mult = max(float(floor_mult), 0.5 ** (max(0, step) / float(half_life_steps)))
    if not max_seconds or max_seconds <= 0:
        return warm * global_mult
    frac = max(0.0, min(1.0, elapsed_s / max_seconds))
    if frac <= decay_start:
        return warm * global_mult
    progress = (frac - decay_start) / max(1e-9, 1.0 - decay_start)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return warm * global_mult * (min_mult + (1.0 - min_mult) * cosine)
