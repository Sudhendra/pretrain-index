import gzip

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
import torch

from dataset import AA, annotate, related
from grade import archive, bootstrap, restore, top_decile
from index_stack import check
from model import Head, VARIANTS, features, optimizer, schedule
from train import check_split, normalize


def test_ca_alignment(tmp_path):
    # Label numbers and author numbers deliberately disagree. Test alternate positions,
    # a calcium ion called CA, zero occupancy, and coordinates in another model.
    lines = """data_MOCK
_entity_poly.pdbx_seq_one_letter_code_can ACDEF
loop_
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.occupancy
_atom_site.pdbx_PDB_model_num
_atom_site.auth_seq_id
A 1 CA C 0.50 1 103
A 1 CA C 0.50 1 103
A 2 CA C 0.0 1 104
A 3 CA C 1.0 2 105
A 3 CA CA 1.0 1 105
B 3 CA C 1.0 1 105
A 4 N N 1.0 1 106
A 5 CA C 1.0 1 107
loop_
_struct_ref.db_name
_struct_ref.pdbx_db_accession
UNP TEST-1
"""
    path = tmp_path / "mock.cif.gz"
    path.write_bytes(gzip.compress(lines.encode()))
    row = dict(pdb="mock", seq="ACDEF", chain="A")
    labelled = annotate(row, path)
    assert labelled["missing"] == "01110"
    assert labelled["uniprot"] == ["TEST"]
    assert annotate({**row, "seq": "ACDEG"}, path) is None


def test_similarity_and_leakage():
    assert related(AA * 5, AA * 4 + "GGGG")
    assert not related("F" * 80, "G" * 80)
    a = dict(
        uniprot=["one"],
        year=2018,
        split="train",
        seq=AA * 5,
        pdb="one",
        missing="0" * 100,
    )
    b = dict(a, seq=AA[::-1] * 5, pdb="two", year=2023, split="test")
    with pytest.raises(ValueError):
        check_split([a, b])
    with pytest.raises(ValueError):
        check_split([{**a, "year": 2023}])
    check_split([a, {**b, "uniprot": ["two"]}])


def test_train_only_statistics():
    train = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    test = torch.tensor([[90.0, 80.0]])
    mean, std = normalize(dict(train=[(train, None, None)], test=[(test, None, None)]))
    torch.testing.assert_close(mean, torch.tensor([2.0, 3.0]))
    assert (std < 2).all() and (test > 50).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_padding_never_changes_real_outputs(variant):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    m = Head(variant, 6).eval()
    x = torch.randn(1, 45, 6)
    f = features(AA * 2 + "ACDEG")[None]
    valid = torch.arange(45)[None, :] < 40
    a = m(x, f, valid)[:, :40]
    b = m(x[:, :40], f[:, :40], valid[:, :40])
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_optimizer_and_local_corpus():
    assert len(check()) == 6
    assert schedule(8, 100) == 1 and schedule(100, 100) == pytest.approx(0.1)
    assert schedule(1, 100) < schedule(2, 100)
    for group in optimizer(Head("hybrid", 6), 0.002).param_groups:
        assert all((p.ndim > 1) == (group["weight_decay"] > 0) for p in group["params"])


def test_ties_paired_bootstrap_and_replay(tmp_path):
    rows = [
        dict(pdb=str(i), seq="A" * 24, missing="0" * 10 + x + "0" * 10, split="test")
        for i, x in enumerate(("0110", "1000", "0101"))
    ]
    scores = {
        str(i): np.pad(p, (10, 10))
        for i, p in enumerate(
            ([0.1, 0.2, 0.1, 0.6], [0.2, 0.1, 0.5, 0.6], [0.3, 0.2, 0.4, 0.1])
        )
    }
    counts = np.array([[1, 1, 1], [0, 3, 0], [2, 1, 0]])
    actual = bootstrap(rows, scores, counts)
    for weights, ap in zip(counts, actual):
        ids = np.repeat(np.arange(3), weights)
        y = [int(c) for i in ids for c in rows[i]["missing"][10:-10]]
        p = np.concatenate([scores[str(i)][10:-10] for i in ids])
        assert ap == pytest.approx(average_precision_score(y, p))
    assert top_decile(np.array([1, 0, 1]), np.ones(3)) == pytest.approx(2 / 3)
    path = tmp_path / "test.npz"
    archive(rows, {"model": scores}, path)
    reloaded = restore(rows, path)
    np.testing.assert_allclose(reloaded["model"]["1"], scores["1"])
    with pytest.raises(ValueError):
        restore(rows[::-1], path)


def test_repeat_discordance():
    from repeats import agreement

    rows = [dict(split="test", pdb="A", missing="01110")]
    pairs = [dict(original="A", missing="10110")]
    result = agreement(rows, pairs, trim=1)
    assert result == dict(
        pairs=1,
        pairs_with_disagreement=1,
        positions=3,
        missing_in_either=3,
        missing_in_both=2,
        discordant=1,
    )


def test_observed_regions():
    from figure import regions

    starts, ends = regions("0011001")
    assert list(zip(starts, ends)) == [(2, 4), (6, 7)]
    starts, ends = regions("110001011")
    assert list(zip(starts, ends)) == [(0, 2), (5, 6), (7, 9)]


def test_fusion_is_chain_local_and_validation_only():
    from blend import choose, combine
    from grade import ap

    a = np.ones(24)
    b = np.zeros(24)
    np.testing.assert_allclose(combine(a, b, 0.25, 5), 0.75)
    rows = [dict(pdb="v", split="val", seq="A" * 24, missing="0" * 11 + "1" + "0" * 12)]
    values = {"linear": {"v": a}, "hybrid": {"v": b}}
    selected = choose(rows, values, ap)
    assert selected["blend"]["window"] == 1
    with pytest.raises(ValueError):
        choose([dict(rows[0], split="test")], values, ap)
