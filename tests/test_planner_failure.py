"""Production CLI must fail without saving a prediction when inference fails."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

MAIN = Path(sys.argv.pop(1)).resolve()


def write_zeros(path, shape):
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': " + str(shape) + ", }"
    header += " " * ((64 - (10 + len(header) + 1) % 64) % 64) + "\n"
    count = 1
    for dimension in shape:
        count *= dimension
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode() + bytes(count * 4))


class PlannerFailure(unittest.TestCase):
    def test_failed_inference_writes_no_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            sample = package / "samples" / "0"
            sample.mkdir(parents=True)
            write_zeros(sample / "video.npy", (1, 3, 4, 256, 512))
            write_zeros(sample / "status.npy", (1, 16))
            for artifact, error in (("fail-warmup", "Planner warmup failed"),
                                    ("fail-sample", "Inference failed for")):
                with self.subTest(artifact=artifact):
                    result = subprocess.run([str(MAIN), "--mode=run-package", "--engine_file=" + artifact,
                                             "--package_dir=" + str(package), "--out_name=prediction.npy"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(error, result.stderr)
                    self.assertFalse((sample / "prediction.npy").exists())


if __name__ == "__main__":
    unittest.main()
