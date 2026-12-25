import numpy as np
from tools.kaggle_curriculum import (
    CHAR_SOURCE, POSES, TRAIN_POSES, EXPRESSIONS, ICON_PROMPTS, SKETCH_PROMPTS,
    character, character_batch, character_holdout, fit_tokens, svg_holdout,
    benchmark_sample, balanced_pick, trim_replay, timed_lr_multiplier
)
from vision import score_rollout_visual
from tools.comic_v2 import V2Tokenizer, save_v2_svg
from tools.auto_train_v2 import _flatten_svg_path, parse_colored_svg


def test_character_split_and_full_sequences():
    train = character_batch(1, 24)
    val = character_holdout()
    assert {r["label"] for r in train} == set(POSES)
    assert {r["identity"] for r in train}.isdisjoint({r["identity"] for r in val})
    assert len({r["identity"] for r in train}) == 4
    assert all(r["source"] == CHAR_SOURCE and len(r["styled"]) >= 12 for r in train)
    # Tiny token budget is rejected, never terminated halfway through a drawing.
    tok = V2Tokenizer(grid=.0125, merges=[])
    assert fit_tokens(train[0], tok, 8) is None


def test_svg_split_arc_transform(tmp_path):
    assert svg_holdout(("u","cat","openmoji","1F408")) == svg_holdout(("u","cat","twemoji","1f408"))
    arc = _flatten_svg_path("M 0 0 A 10 10 0 0 1 20 0")[0]
    assert np.min(arc[:,1]) < -9
    p = tmp_path / "transform.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"><defs><rect width="50" height="50"/></defs><g transform="translate(100 0)"><rect width="10" height="10"/></g><rect width="10" height="10" fill="none" stroke="black"/></svg>')
    rs = parse_colored_svg(p)
    assert len(rs) == 2 and rs[0][0][:,0].min() > .8
    assert parse_colored_svg(p, max_strokes=1) == []


def test_benchmark_prompt_coverage_and_stability():
    groups = {CHAR_SOURCE: character_holdout()}
    for name, prompts in (("quickdraw", SKETCH_PROMPTS), ("openmoji", ICON_PROMPTS), ("twemoji", ICON_PROMPTS)):
        groups[name] = [{"source": name, "label": label, "id": f"{label}-{i}"}
                        for label in prompts for i in range(2)]
    samples = benchmark_sample(groups)
    assert len(samples) == len(POSES) + len(SKETCH_PROMPTS) + 2 * len(ICON_PROMPTS)
    reversed_samples = benchmark_sample({name: records[::-1] for name, records in groups.items()})
    assert [r["id"] for r in samples] == [r["id"] for r in reversed_samples]
    assert svg_holdout(("url", "grinning face", "openmoji", "1F600"))


def test_balanced_pick_replay_and_timed_lr():
    sources = ["openmoji", CHAR_SOURCE, "twemoji", "quickdraw"]
    pool = [{"source": s, "label": f"{s}_0", "id": f"{s}_0"} for s in sources]
    rng = np.random.default_rng(0)
    picks = [balanced_pick(pool, rng)["source"] for _ in range(4000)]
    counts = {s: picks.count(s) for s in sources}
    assert all(850 <= counts[s] <= 1150 for s in sources), counts

    # FIFO slicing would evict 'house'/'tree' after 60 'cat' items; trim_replay keeps every label.
    qd = ([{"source": "quickdraw", "label": "house", "id": f"h{i}"} for i in range(5)]
          + [{"source": "quickdraw", "label": "tree", "id": f"t{i}"} for i in range(5)]
          + [{"source": "quickdraw", "label": "cat", "id": f"c{i}"} for i in range(60)])
    kept = trim_replay(qd, ["quickdraw"], per_source=12)
    assert len(kept) == 12
    assert {r["label"] for r in kept} == {"house", "tree", "cat"}

    assert timed_lr_multiplier(0, 100, 0, 1000) < 0.05
    assert timed_lr_multiplier(500, 100, 500, 1000) == 1.0
    mid = timed_lr_multiplier(500, 100, 850, 1000)
    end = timed_lr_multiplier(500, 100, 1000, 1000)
    assert 0.15 < mid < 1.0 and abs(end - 0.15) < 1e-9
    # Cross-session global decay prevents resetting back to full peak LR on resume.
    assert abs(timed_lr_multiplier(150_000, 100, 0, 1000, half_life_steps=150_000) - 0.5) < 1e-9
    assert abs(timed_lr_multiplier(900_000, 100, 0, 1000, half_life_steps=150_000, floor_mult=0.25) - 0.25) < 1e-9


def test_extra_poses_expressions_and_spike_penalty():
    tok = V2Tokenizer(grid=.0125, merges=[])
    recs = character_batch(1, 20, poses=TRAIN_POSES)
    assert {r["label"] for r in recs} == set(TRAIN_POSES)
    # Unmerged base tokens are ~2.5x longer than merged Round 4 tokens (274-317); check compact output.
    base_smile = len(tok.encode_styled(character(42, "pointing", expression="smile")["styled"]))
    for expr in EXPRESSIONS:
        r = character(42, "pointing", expression=expr)
        assert 0 < len(tok.encode_styled(r["styled"])) <= base_smile + 80
    # Holdout stays on original 6 benchmark poses only.
    assert {r["label"] for r in character_holdout()} == set(POSES)

    # Normal drawing stays inside [0, 1]; exploding spike is flagged out_of_bounds.
    clean = np.array([[0.1, 0.1, 0.0], [0.9, 0.9, 1.0], [0.1, 0.9, 0.0], [0.9, 0.1, 1.0]], dtype=np.float32)
    spike = np.array([[0.1, 0.1, 0.0], [0.5, 4.5, 1.0], [0.1, 0.9, 0.0], [0.9, 0.1, 1.0]], dtype=np.float32)
    s_clean, r_clean = score_rollout_visual(clean, clean, np.array([1, 2, 3, 4]), True, 2.5, 2)
    s_spike, r_spike = score_rollout_visual(spike, clean, np.array([1, 2, 3, 4]), True, 2.5, 2)
    assert r_clean != "out_of_bounds"
    assert r_spike == "out_of_bounds" and s_spike < s_clean * 0.6


def test_quickdraw_categories_unique_and_expanded():
    from tools.kaggle_train_v2 import QUICKDRAW_CATEGORIES

    assert len(QUICKDRAW_CATEGORIES) >= 40
    assert len(QUICKDRAW_CATEGORIES) == len(set(QUICKDRAW_CATEGORIES))
    assert set(SKETCH_PROMPTS) <= set(QUICKDRAW_CATEGORIES)


def test_augment_flip_and_label_guard():
    from tools.auto_train_v2 import _augment_styled
    from tools.kaggle_train_v2 import _can_flip_label

    assert _can_flip_label("cat") and _can_flip_label("walking")
    assert not _can_flip_label("left arrow") and not _can_flip_label("clock face")
    pts = np.array([[0.1, 0.2], [0.8, 0.2], [0.8, 0.8]])
    styled = [(pts, 1, 0, 0)]
    xs_no_flip = [_augment_styled(styled, np.random.default_rng(s), allow_flip=False)[0][0][0, 0] for s in range(20)]
    xs_flip = [_augment_styled(styled, np.random.default_rng(s), allow_flip=True)[0][0][0, 0] for s in range(20)]
    assert all(x < 0.3 for x in xs_no_flip)
    assert any(x > 0.7 for x in xs_flip) and any(x < 0.3 for x in xs_flip)


def test_openmoji_catalog_keeps_compound_skips_skin_tones(tmp_path):
    import json
    from tools.auto_train_v2 import _load_openmoji_catalog

    cache = tmp_path / "openmoji.json"
    cache.write_text(json.dumps([
        {"hexcode": "1F431", "group": "animals-nature", "annotation": "cat face"},
        {"hexcode": "1F408-200D-2B1B", "group": "animals-nature", "annotation": "black cat"},
        {"hexcode": "1F44B-1F3FD", "group": "objects", "annotation": "waving hand"},
        {"hexcode": "1F1EE-1F1F3", "group": "flags", "annotation": "flag: india"},
    ]), encoding="utf-8")
    kept = _load_openmoji_catalog(str(cache))
    assert kept == [("1F431", "cat face"), ("1F408-200D-2B1B", "black cat")]
