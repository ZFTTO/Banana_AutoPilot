import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.dataset import DatasetWriter, load_session


class DatasetWriterTests(unittest.TestCase):
    def test_image_failure_does_not_create_label_or_increment_count(self):
        with TemporaryDirectory() as directory:
            writer = DatasetWriter(directory)
            writer.start()
            session_path = Path(directory) / writer.current_session_name

            with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
                written = writer.write(b"jpeg", throttle=0.5, steering=0.1)
            writer.stop()

            with (session_path / "labels.csv").open(newline="") as labels:
                rows = list(csv.DictReader(labels))
            self.assertFalse(written)
            self.assertEqual(rows, [])
            self.assertEqual(writer.frame_count, 0)

    def test_successful_sample_uses_camera_receive_time(self):
        with TemporaryDirectory() as directory:
            writer = DatasetWriter(directory)
            writer.start()
            session_path = Path(directory) / writer.current_session_name
            self.assertTrue(
                writer.write(b"jpeg", 0.5, 0.1, timestamp=123.456)
            )
            writer.stop()

            with (session_path / "labels.csv").open(newline="") as labels:
                row = next(csv.DictReader(labels))
            self.assertEqual(row["timestamp"], "123.456000")
            self.assertTrue((session_path / "images" / row["image"]).is_file())

    def test_metadata_failure_still_resets_writer_state(self):
        with TemporaryDirectory() as directory:
            writer = DatasetWriter(directory)
            writer.start()
            with patch.object(Path, "write_text", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    writer.stop()
            self.assertFalse(writer.is_active)


class LoadSessionTests(unittest.TestCase):
    def test_loads_the_format_written_by_writer(self):
        with TemporaryDirectory() as directory:
            writer = DatasetWriter(directory)
            writer.start()
            session_path = Path(directory) / writer.current_session_name
            writer.write(b"jpeg", 0.25, -0.5, timestamp=12.0)
            writer.stop()

            frames = load_session(session_path)

            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].throttle, 0.25)
            self.assertEqual(frames[0].steering, -0.5)


if __name__ == "__main__":
    unittest.main()
