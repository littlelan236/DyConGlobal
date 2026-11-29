"""Path resolution does not authenticate ownership or frozen run snapshots."""
from core.io import owned_path


def test_owned_path_resolves_root_parent_absolute_and_external_alias_without_io(tmp_path, monkeypatch):
    import core.io as io

    project = tmp_path / 'project'
    project.mkdir()
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'resolved-config.json').write_text('intentionally not JSON')
    (project / 'runs').mkdir()
    (project / 'runs' / 'alias').symlink_to(external, target_is_directory=True)

    def unexpected_authentication(*args, **kwargs):
        raise AssertionError('owned_path must not read or hash a snapshot')

    monkeypatch.setattr(io, 'read_json', unexpected_authentication)
    monkeypatch.setattr(io, 'hash_json', unexpected_authentication)
    monkeypatch.setattr(io, 'sha256', unexpected_authentication)
    assert owned_path(project, '.') == project
    assert owned_path(project, '../outside') == tmp_path / 'outside'
    assert owned_path(project, external / 'artifact') == external / 'artifact'
    assert owned_path(project, 'runs/alias/artifact') == external / 'artifact'
