import zipfile
import pytest
from export_submission import export


def test_budget_and_threshold(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'a.txt').write_text('0 0.5 0.5 0.2 0.2 0.9\n0 0.5 0.5 0.1 0.1 0.3\n')
    (src / 'b.txt').write_text('')
    report = export(src, tmp_path / 'budget', budget=1, expected_images=2)
    assert report['rows'] == 1
    with zipfile.ZipFile(tmp_path / 'budget.zip') as z:
        assert z.read('b.txt') == b''
        assert z.testzip() is None
    assert export(src, tmp_path / 'threshold', confidence=.3, expected_images=2)['rows'] == 2
    with pytest.raises(FileExistsError):
        export(src, tmp_path / 'budget', budget=1, expected_images=2)
    with pytest.raises(ValueError):
        export(src, tmp_path / 'too_many', budget=3, expected_images=2)
    with pytest.raises(ValueError):
        export(src, tmp_path / 'nan', confidence=float('nan'), expected_images=2)


def test_reject_invalid_box(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'a.txt').write_text('0 1.5 0.5 0.2 0.2 0.9\n')
    with pytest.raises(ValueError, match='normalized box'):
        export(src, tmp_path / 'out', budget=1, expected_images=1)
