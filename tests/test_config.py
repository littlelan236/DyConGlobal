import pytest

from core.config import Images


def test_image_prepare_workers_supports_24(cfg):
    assert Images.model_validate({**cfg['images'], 'load_workers': 24}).load_workers == 24
    with pytest.raises(ValueError):
        Images.model_validate({**cfg['images'], 'load_workers': 25})


def test_image_reservation_limit_can_be_unset(cfg):
    assert Images.model_validate({**cfg['images'], 'max_reserved_bytes': None}).max_reserved_bytes is None
