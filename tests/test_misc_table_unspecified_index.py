import pandas as pd
import pytest

import audformat


def test_copy_misc_table_without_index():
    table = audformat.MiscTable(None)
    table["value"] = audformat.Column()

    result = table.copy()

    assert result.levels is None
    pd.testing.assert_frame_equal(result.df, table.df)
    assert result["value"] is not table["value"]


@pytest.mark.parametrize("inplace", [False, True])
def test_extend_misc_table_without_index(inplace):
    table = audformat.MiscTable(None)
    table["value"] = audformat.Column()
    index = pd.Index([3, 1, 3], name="row")
    expected = pd.Index([3, 1], name="row", dtype="Int64")

    result = table.extend_index(index, fill_values={"value": "ready"}, inplace=inplace)

    assert (result is table) == inplace
    pd.testing.assert_index_equal(result.index, expected)
    assert result.levels == {"row": "int"}
    assert result["value"].get().tolist() == ["ready", "ready"]
    if not inplace:
        assert table.levels is None
        assert table.df.empty
    with pytest.raises(ValueError, match="Cannot extend"):
        result.extend_index(pd.Index([4], name="different"), inplace=True)


@pytest.mark.parametrize("name", [None, "value"])
def test_misc_table_without_index_rejects_invalid_level_names(name):
    table = audformat.MiscTable(None)
    table["value"] = audformat.Column()

    with pytest.raises(ValueError, match=r"[Ii]ndex (with levels|level)"):
        table.extend_index(pd.Index([1], name=name), inplace=True)

    assert table.levels is None
    assert table.df.empty


def test_misc_table_adopts_file_named_integer_index():
    index = pd.Index([3, 1], name="file")
    expected = audformat.MiscTable(index)
    table = audformat.MiscTable(None).extend_index(index)

    pd.testing.assert_index_equal(table.index, expected.index)
    assert table.levels == expected.levels
    result = table.extend_index(pd.Index([4], name="file"))
    pd.testing.assert_index_equal(
        result.index, pd.Index([3, 1, 4], name="file", dtype="Int64")
    )
