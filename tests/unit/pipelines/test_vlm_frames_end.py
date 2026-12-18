"""A moment at the video's very end reads its last frame (spec 032 journeys)."""

import pytest

from tests.fixtures.synthetic_video import SyntheticVideoSpec, write_synthetic_video_avi

cv2 = pytest.importorskip("cv2")

from videoannotator.pipelines.vlm_annotation import frames, sampling


@pytest.mark.parametrize("fourcc", ["MJPG", "VP80"])
def test_every_grid_point_of_a_whole_video_has_a_frame(tmp_path, fourcc):
    path = tmp_path / ("clip.avi" if fourcc == "MJPG" else "clip.webm")
    write_synthetic_video_avi(
        path, SyntheticVideoSpec(fps=10, num_frames=100), fourcc_code=fourcc
    )
    meta = frames.video_metadata(str(path))
    points = sampling.sample_points(meta["duration"], 5.0)
    assert points == [0.0, 5.0, 10.0]

    cap = cv2.VideoCapture(str(path))
    try:
        read = [
            frames.read_sample(cap, meta["fps"], meta["duration"], t, None, 0.1)
            for t in points
        ]
    finally:
        cap.release()
    assert [s[0].frame_number for s in read] == [0, 50, 99]
