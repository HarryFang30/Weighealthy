from weighealthy.data import download
from weighealthy.data.download import PREFIX, RemoteFile, complete_dishes


def _side(dish: str, camera: str) -> RemoteFile:
    return RemoteFile(f"{PREFIX}imagery/side_angles/{dish}/camera_{camera}.h264", 10)


def _depth(dish: str) -> RemoteFile:
    return RemoteFile(f"{PREFIX}imagery/realsense_overhead/{dish}/depth_raw.png", 10)


def test_remote_file_paths():
    item = _side("dish_1", "A")
    assert item.relative_path == "imagery/side_angles/dish_1/camera_A.h264"
    assert item.dish_id == "dish_1"


def test_complete_dishes_need_four_videos_and_depth():
    files = [_side("dish_full", camera) for camera in "ABCD"] + [_depth("dish_full")]
    files += [_side("dish_no_top", camera) for camera in "ABCD"]
    files += [_side("dish_three", camera) for camera in "ABC"] + [_depth("dish_three")]
    assert complete_dishes(files) == ["dish_full"]


def test_download_resumes_by_skipping_complete_files(tmp_path, monkeypatch):
    done = RemoteFile(f"{PREFIX}metadata/a.csv", 3)
    missing = RemoteFile(f"{PREFIX}metadata/b.csv", 3)
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "a.csv").write_text("abc")

    fetched = []
    monkeypatch.setattr(download, "_fetch", lambda item, root: fetched.append(item))
    download.download([done, missing], tmp_path, workers=2)

    assert fetched == [missing]
