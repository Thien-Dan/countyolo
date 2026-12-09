"""UI routing and file output checks; heavyweight model inference is stubbed explicitly."""
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from app.video_ui import EXNOISE, METHODS, load_frames, run_video


@pytest.fixture
def frames(tmp_path):
    for name in ('10.png', '2.png', '1.png'):
        Image.new('RGB', (64, 48), 'gray').save(tmp_path / name)
    return tmp_path


def test_directory_order_limit_and_zero(frames):
    assert [p.name for p in load_frames(None, str(frames), 3, 0)] == ['1.png', '2.png', '10.png']
    assert len(load_frames(None, str(frames), 3, 2)) == 2
    with pytest.raises(ValueError):
        load_frames(None, str(frames / 'missing'), 3, 0)


def test_video_sampling_and_limit(tmp_path):
    path = tmp_path / 'input.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (64, 48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    assert len(load_frames(path, '', 3, 0)) == 6
    assert len(load_frames(path, '', 3, 2)) == 2


def _sampled_branch(index, frames, text, fps, stride, device, offload_state_to_cpu):
    for path in frames:
        with Image.open(path) as image:
            assert image.size == (64, 48)
    return (METHODS[index], tuple(frames), device, (text, fps, stride, offload_state_to_cpu))


@pytest.mark.parametrize('devices,expected', [
    (('gpu0',), ('gpu0', 'gpu0', 'gpu0')),
    (('gpu0', 'gpu1'), ('gpu0', 'gpu1', 'gpu0')),
    (('gpu0', 'gpu1', 'gpu2'), ('gpu2', 'gpu1', 'gpu0')),
])
def test_comparison_reuses_upload_and_routes_results(tmp_path, devices, expected):
    from app.video_compare import compare_video

    video = tmp_path / 'input.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 12, (64, 48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    with patch('app.video_compare.run_branch', _sampled_branch):
        initial, first, second, final = list(compare_video(video, '', 'penguin', 3, 4, devices, True))

    assert [sum(method in update for method in METHODS) for update in (initial, first, second, final)] == [0, 1, 2, 3]
    assert final[::4] == tuple(METHODS)
    assert final[2::4] == expected
    assert final[3::4] == (('penguin', 3, 4.0, True),) * 3
    assert final[1] == final[5] == final[9]
    assert len(final[1]) == 4 and not final[1][0].exists()


@pytest.mark.parametrize('method', METHODS[:2])
def test_sam_ui_routes_and_writes_outputs(method, frames):
    called = {}

    def backend(model, selected, text, device, **kwargs):
        called.update(model=model, text=text, **kwargs)
        for i, path in enumerate(selected):
            kwargs['on_frame'](i, Image.open(path), {1: np.array([100, 101, 164], dtype=np.int32)}, 1)
        return dict(count=2, stitched_count=1, sec=0.1, frame_counts=[1] * len(selected))

    target = ('video.count_sam2.count_video' if method == METHODS[0]
              else 'video.ov_dquo_sam2_pipeline.count_video_ov_dquo_sam2')
    loaded = []
    with patch(target, backend):
        summary, video, fig, result_file = run_video(method, None, str(frames), ' penguin ', 3, 0,
                                                    lambda ck: loaded.append(ck) or 'countyolo',
                                                    lambda: 'ov', 'cpu', lambda *a, **k: None)
    assert '**2**' in summary
    cap = cv2.VideoCapture(video)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()
    result = json.loads(Path(result_file).read_text())
    assert result['ui_method'] == method and result['ui_processed_frames'] == 3
    assert called['text'] == 'penguin'
    if method == METHODS[0]:
        assert loaded == [str(EXNOISE)] and called['min_mass'] == 0.2
    else:
        assert not loaded and called['model'] == 'ov'
        assert called['threshold'] == 0.26 and called['tile_trigger'] == 400
        assert 'sau ghép ID: 1' in summary
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_countfast_ui_uses_final_prediction(frames):
    def backend(prompt, cfg, **kwargs):
        assert cfg.use_sahi and cfg.clip_verify and cfg.threshold == 0.26
        assert len(kwargs['frame_paths']) == 3
        payload = dict(identity={'prediction': 7}, frames=[{'confirmed': []}] * 3)
        (kwargs['output_dir'] / 'points.json').write_text(json.dumps(payload))
        return dict(prediction=7, seconds={'total': 0.1}, config=cfg.to_dict())

    with patch('countfast.run_countfast_video', backend):
        summary, video, fig, result_file = run_video(METHODS[2], None, str(frames), 'penguin', 4, 0,
                                                    lambda _: pytest.fail('Wrong model'),
                                                    lambda: pytest.fail('Wrong detector path'),
                                                    'cpu', lambda *a, **k: None)
    assert '**7**' in summary
    assert json.loads(Path(result_file).read_text())['prediction'] == 7
    cap = cv2.VideoCapture(video)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert cap.get(cv2.CAP_PROP_FPS) == 4
    cap.release()
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_ui_build_and_no_removed_engines():
    from app.app import build
    from app.image_ui import IMAGE_METHODS
    config = build().config
    radios = [c['props']['choices'] for c in config['components'] if c['type'] == 'radio']
    assert len(radios) == 2
    assert [c[0] for c in radios[0]] == IMAGE_METHODS
    assert [c[0] for c in radios[1]] == METHODS
    assert not any('Grounding DINO' in str(c['props'].get('label', '')) for c in config['components'])


def test_invalid_input_never_loads_models(frames):
    def fail(*args):
        pytest.fail('Model loaded before validation')
    for method, text, maximum in [('SAM 3', 'person', 0), (METHODS[0], '', 0), (METHODS[1], 'person', 2)]:
        with pytest.raises(ValueError):
            run_video(method, None, str(frames), text, 3, maximum, fail, fail, 'cpu', lambda *a, **k: None)


def test_gradio_video_endpoint(frames):
    """Exercise the actual queued HTTP endpoint, including output serialization."""
    from app.app import build
    from gradio_client import Client

    def backend(model, selected, text, device, **kwargs):
        for i, path in enumerate(selected):
            kwargs['on_frame'](i, Image.open(path), {1: np.array([100, 101], dtype=np.int32)}, 1)
        return dict(count=1, sec=0.1, frame_counts=[1] * len(selected))

    demo = build().queue(default_concurrency_limit=1)
    try:
        with patch('video.count_sam2.count_video', backend), patch('app.app.get_model', return_value=object()):
            _, url, _ = demo.launch(server_name='127.0.0.1', share=False, inline=False,
                                   prevent_thread_lock=True, quiet=True)
            result = Client(url, verbose=False).predict(METHODS[0], None, str(frames), 'penguin', 3, 0,
                                                         api_name='/count_in_video')
            assert '**1**' in result[0]
            assert Path(result[1]).is_file()
            assert Path(result[3]).is_file()
    finally:
        demo.close()
