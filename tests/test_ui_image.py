"""Image modes use detector/SAHI outputs, without temporal processing."""
from unittest.mock import patch

import numpy as np
import pytest

from app.image_ui import IMAGE_METHODS, count_ov_image


class Detector:
    def __init__(self):
        self.calls = []

    def detect_with_features(self, image, text, **kwargs):
        self.calls.append((image.size, text, kwargs))
        return dict(boxes_xyxy=np.array([[2, 3, 12, 14]], dtype=np.float32),
                    scores=np.array([0.9], dtype=np.float32), tiled=False)


def test_detector_image_counts_boxes_and_routes():
    from app.app import count_image
    detector = Detector()
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    with patch('app.app.get_ov_detector', return_value=detector), patch('app.app.get_model') as countyolo:
        summary, annotated, density, maps = count_image(IMAGE_METHODS[1], image, ' penguin ', [], True, True, 400, 0.2)
    assert '**1**' in summary
    assert annotated.shape == image.shape and np.any(annotated)
    assert density['visible'] is False and maps['value'] == []
    assert detector.calls == [((64, 48), 'penguin', dict(threshold=0.26, tile_trigger=400))]
    countyolo.assert_not_called()


def test_countfast_image_uses_real_sahi_and_no_tracks():
    detector = Detector()
    summary, annotated = count_ov_image(IMAGE_METHODS[2], np.zeros((48, 64, 3), dtype=np.uint8), 'penguin', detector)
    assert len(detector.calls) == 5
    assert all(call[2] == dict(threshold=0.26, tile_trigger=0) for call in detector.calls)
    assert 'SAHI 2×2' in summary and 'không chạy SAM 2.1' in summary
    assert np.any(annotated)


def test_empty_detection_returns_zero():
    detector = Detector()
    detector.detect_with_features = lambda *a, **k: dict(boxes_xyxy=np.empty((0, 4)), scores=np.empty(0), tiled=False)
    for mode in IMAGE_METHODS[1:]:
        summary, image = count_ov_image(mode, np.zeros((48, 64, 3), dtype=np.uint8), 'penguin', detector)
        assert '**0**' in summary and not np.any(image)


def test_invalid_method_is_rejected():
    from app.app import count_image
    with pytest.raises(Exception, match='Phương pháp ảnh không hợp lệ'):
        count_image('SAM 3', np.zeros((48, 64, 3), dtype=np.uint8), 'penguin', [], False, False, 400, 0.2)
