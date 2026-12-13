"""The {nickname}_{run_id} folder contract round-trips through one module."""

from quasar.runs.nicknames import nicknamed_run_id, run_id_from_folder


def test_round_trip_encode_then_decode():
    h = "0112c866eb51d018"
    folder = nicknamed_run_id(h)
    assert folder.endswith(f"_{h}")
    assert run_id_from_folder(folder) == h


def test_hash_only_folder_passthrough():
    h = "abc123def456abcd"
    assert run_id_from_folder(h) == h


def test_resolve_run_path_matches_both_layouts(tmp_path, monkeypatch):
    import quasar.runs.paths as paths

    monkeypatch.setenv("QUASAR_RUNS_ROOT", str(tmp_path))
    h = "0112c866eb51d018"
    (tmp_path / nicknamed_run_id(h)).mkdir()

    found = paths.resolve_run_path(h)
    assert found is not None
    assert run_id_from_folder(found.name) == h

    # And a legacy hash-only folder resolves too.
    h2 = "abc123def456abcd"
    (tmp_path / h2).mkdir()
    assert paths.resolve_run_path(h2).name == h2
