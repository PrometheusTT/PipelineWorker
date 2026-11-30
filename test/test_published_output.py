"""Power-loss recovery checks for derived-image publication."""

import struct
import tempfile
import unittest
from pathlib import Path

from published_output import complete_v3draw, complete_pbd, complete_tiff, publish_derived_file
from unittest.mock import patch


def tiny_v3draw(payload=b"\x01\x02"):
    return (
        struct.pack("<24s", b"raw_image_stack_by_hpeng")
        + b"L"
        + struct.pack("<h", 1)
        + struct.pack("<4I", 2, 1, 1, 1)
        + payload
    )


class PublishedOutputTests(unittest.TestCase):
    def test_scientific_mip_validation_does_not_decode_or_disable_pixel_guard(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'mip.tif'
            Image.new('L',(5,7),color=12).save(target)
            with patch.object(Image,'MAX_IMAGE_PIXELS',1):
                self.assertTrue(complete_tiff(target))
                self.assertEqual(Image.MAX_IMAGE_PIXELS,1)
            with target.open('r+b') as handle:
                handle.truncate(target.stat().st_size-1)
            self.assertFalse(complete_tiff(target))

    def test_crop_resume_rebuilds_nonempty_corrupt_pbd(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'123.v3dpbd'
            target.write_bytes(b'interrupted crop')
            self.assertFalse(complete_pbd(target))
            payload = (b'v3d_volume_pkbitdf_encod'+b'L'+struct.pack('<h4I',1,2,1,1,1)+b'\x01\x01\x02')
            publish_derived_file(target, lambda temporary: Path(temporary).write_bytes(payload), complete_pbd)
            self.assertTrue(complete_pbd(target))

    def test_pbd_packets_must_account_for_every_voxel(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "cell.v3dpbd"
            for endian, marker in [("<", b"L"), (">", b"B")]:
                for width, encoded in [(1, bytes([1, 10, 20, 34, 0])),
                                       (2, bytes([0, 1, 0, 34, 0, 0]))]:
                    header = b"v3d_volume_pkbitdf_encod" + marker + struct.pack(endian+"h4I", width, 4, 1, 1, 1)
                    target.write_bytes(header + encoded)
                    self.assertTrue(complete_pbd(target))
                    for invalid in (encoded[:-1], encoded + bytes([128]), bytes([34, 0])):
                        target.write_bytes(header + invalid)
                        self.assertFalse(complete_pbd(target))

    def test_v3draw_rejects_truncated_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "image.v3draw"
            target.write_bytes(tiny_v3draw())
            self.assertTrue(complete_v3draw(target))
            target.write_bytes(tiny_v3draw(b"\x01"))
            self.assertFalse(complete_v3draw(target))

    def test_failed_build_does_not_publish_partial_result(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "image.v3draw"

            def interrupted(temporary):
                Path(temporary).write_bytes(tiny_v3draw(b"\x01"))
                raise OSError("simulated power loss")

            with self.assertRaises(OSError):
                publish_derived_file(target, interrupted, complete_v3draw)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(directory).glob("*.partial*")), [])

            def complete(temporary):
                Path(temporary).write_bytes(tiny_v3draw())

            self.assertEqual(
                publish_derived_file(target, complete, complete_v3draw),
                target,
            )
            self.assertTrue(complete_v3draw(target))

    def test_legacy_incomplete_output_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "image.v3draw"
            target.write_bytes(tiny_v3draw(b"\x01"))
            calls = []

            def complete(temporary):
                calls.append(temporary)
                Path(temporary).write_bytes(tiny_v3draw())

            publish_derived_file(target, complete, complete_v3draw)
            self.assertEqual(len(calls), 1)
            self.assertEqual(target.read_bytes(), tiny_v3draw())
            publish_derived_file(target, complete, complete_v3draw)
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
