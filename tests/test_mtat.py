from aa_benchmark.datasets.mtat import (
    load_clip_paths,
    load_mtat_triplets,
    triplet_clip_ids,
)

_COMPARISONS = (
    '"clip1_id"\t"clip2_id"\t"clip3_id"\t"clip1_numvotes"\t"clip2_numvotes"\t"clip3_numvotes"'
    '\t"clip1_mp3_path"\t"clip2_mp3_path"\t"clip3_mp3_path"\n'
    # clear outlier = clip3 (6 of 10 votes), agreement 0.6 -> kept
    '"10"\t"20"\t"30"\t"3"\t"1"\t"6"\t"a/x.mp3"\t"b/y.mp3"\t"c/z.mp3"\n'
    # too few votes (total 2) -> dropped
    '"40"\t"50"\t"60"\t"2"\t"0"\t"0"\t"d/p.mp3"\t"e/q.mp3"\t"f/r.mp3"\n'
    # ambiguous (no clear majority: 4/3/3 of 10 = 0.4) -> dropped
    '"70"\t"80"\t"90"\t"4"\t"3"\t"3"\t"g/a.mp3"\t"h/b.mp3"\t"i/c.mp3"\n'
)
_CLIP_INFO = (
    '"clip_id"\t"title"\t"mp3_path"\n'
    '"10"\t"t10"\t"a/x.mp3"\n'
    '"20"\t"t20"\t"b/y.mp3"\n'
    '"30"\t"t30"\t"c/z.mp3"\n'
)


def _make_mtat(tmp_path):
    (tmp_path / "comparisons_final.csv").write_text(_COMPARISONS)
    (tmp_path / "clip_info_final.csv").write_text(_CLIP_INFO)
    return tmp_path


def test_load_mtat_triplets_filters_and_picks_outlier(tmp_path):
    triplets = load_mtat_triplets(str(_make_mtat(tmp_path)))
    assert len(triplets) == 1  # only the clear-majority, enough-votes triplet
    t = triplets[0]
    assert t.outlier == "30"  # clip3 had the most votes
    assert {t.similar_a, t.similar_b} == {"10", "20"}
    assert abs(t.agreement - 0.6) < 1e-9
    assert t.total_votes == 10


def test_triplet_clip_ids_unique(tmp_path):
    triplets = load_mtat_triplets(str(_make_mtat(tmp_path)))
    assert sorted(triplet_clip_ids(triplets)) == ["10", "20", "30"]


def test_load_clip_paths(tmp_path):
    paths = load_clip_paths(str(_make_mtat(tmp_path)))
    assert paths["10"] == "a/x.mp3"
    assert paths["30"] == "c/z.mp3"
