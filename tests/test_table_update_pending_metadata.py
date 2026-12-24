import pytest

import audformat


def _table_with_metadata(name, dtype, rater_type, value):
    db = audformat.Database(name)
    db.schemes["shared"] = audformat.Scheme(dtype=dtype)
    db.raters["shared"] = audformat.Rater(type=rater_type)
    db["table"] = audformat.Table(audformat.filewise_index(["item"]))
    table = db["table"]
    table[name] = audformat.Column(scheme_id="shared", rater_id="shared")
    table[name].set([value])
    return table


@pytest.mark.parametrize("conflict", ["scheme", "rater"])
def test_update_validates_pending_metadata_before_mutating_database(conflict):
    first = _table_with_metadata("first", "int", "human", 2)
    if conflict == "scheme":
        second = _table_with_metadata("second", "str", "human", "value")
    else:
        second = _table_with_metadata("second", "int", "machine", 3)
    db = audformat.Database("destination")
    db["table"] = audformat.Table(audformat.filewise_index(["item"]))

    with pytest.raises(ValueError, match="shared"):
        db["table"].update([first, second])

    assert not db.schemes
    assert not db.raters
    assert not db["table"].columns


def test_update_reuses_compatible_pending_metadata():
    first = _table_with_metadata("first", "int", "human", 2)
    second = _table_with_metadata("second", "int", "human", 3)
    db = audformat.Database("destination")
    db["table"] = audformat.Table(audformat.filewise_index(["item"]))

    db["table"].update([first, second])

    assert list(db.schemes) == ["shared"]
    assert list(db.raters) == ["shared"]
    assert db["table"].df.loc["item"].tolist() == [2, 3]
