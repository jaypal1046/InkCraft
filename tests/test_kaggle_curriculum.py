import numpy as np
from tools.kaggle_curriculum import (
    CHAR_SOURCE, POSES, ICON_PROMPTS, SKETCH_PROMPTS, character_batch, character_holdout,
    fit_tokens, svg_holdout, benchmark_sample
)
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
