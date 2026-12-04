import json
import unittest
from types import SimpleNamespace
from unittest import mock

from scripts.playground import segment


class VideoFrameColorManagementTest(unittest.TestCase):
    def test_probe_video_color_metadata_extracts_hdr_fields(self):
        probe_output = {
            "streams": [
                {
                    "codec_name": "hevc",
                    "profile": "Main 10",
                    "pix_fmt": "yuv420p10le",
                    "color_range": "tv",
                    "color_space": "bt2020nc",
                    "color_transfer": "arib-std-b67",
                    "color_primaries": "bt2020",
                    "side_data_list": [
                        {"side_data_type": "DOVI configuration record"}
                    ],
                }
            ]
        }
        result = SimpleNamespace(stdout=json.dumps(probe_output))

        with mock.patch.object(
            segment.subprocess,
            "run",
            return_value=result,
        ) as run:
            metadata = segment._probe_video_color_metadata("input.MOV")

        self.assertEqual(metadata["color_transfer"], "arib-std-b67")
        self.assertEqual(metadata["color_primaries"], "bt2020")
        self.assertEqual(
            metadata["side_data_types"],
            ["DOVI configuration record"],
        )
        self.assertEqual(run.call_args.args[0][-1], "input.MOV")

    def test_hdr_detection_accepts_hlg_pq_and_dolby_vision(self):
        self.assertTrue(
            segment._video_is_hdr({"color_transfer": "arib-std-b67"})
        )
        self.assertTrue(
            segment._video_is_hdr({"color_transfer": "smpte2084"})
        )
        self.assertTrue(
            segment._video_is_hdr(
                {
                    "color_transfer": "unknown",
                    "side_data_types": ["DOVI configuration record"],
                }
            )
        )
        self.assertFalse(
            segment._video_is_hdr({"color_transfer": "bt709"})
        )

    def test_hdr_filter_converts_to_full_range_srgb(self):
        metadata = {
            "color_range": "tv",
            "color_primaries": "bt2020",
            "color_transfer": "arib-std-b67",
            "color_space": "bt2020nc",
        }

        filter_chain = segment._hdr_to_sdr_filter(
            metadata,
            tone_map="hable",
            sdr_peak_nits=100,
            portrait=True,
        )

        self.assertIn("tin=arib-std-b67", filter_chain)
        self.assertIn("pin=bt2020", filter_chain)
        self.assertIn("tonemap=tonemap=hable:desat=0", filter_chain)
        self.assertIn("t=iec61966-2-1:m=bt709:r=full", filter_chain)
        self.assertIn("transpose=clock", filter_chain)
        self.assertTrue(filter_chain.endswith("format=yuvj420p"))

    def test_sdr_filter_converts_gamut_without_tone_mapping(self):
        metadata = {
            "color_range": "tv",
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "color_space": "bt709",
        }

        filter_chain = segment._sdr_to_srgb_filter(metadata)

        self.assertIn("tin=bt709", filter_chain)
        self.assertIn("pin=bt709", filter_chain)
        self.assertNotIn("tonemap=", filter_chain)
        self.assertIn("t=iec61966-2-1:m=bt709:r=full", filter_chain)

    def test_jpeg_quality_mapping_is_bounded_and_monotonic(self):
        self.assertEqual(segment._jpeg_quality_to_ffmpeg_qscale(100), 2)
        self.assertEqual(segment._jpeg_quality_to_ffmpeg_qscale(1), 31)
        self.assertLess(
            segment._jpeg_quality_to_ffmpeg_qscale(95),
            segment._jpeg_quality_to_ffmpeg_qscale(50),
        )

    def test_frame_sequence_encoder_tags_bt709_sdr(self):
        with mock.patch.object(segment.subprocess, "run") as run:
            segment._encode_sdr_frame_sequence(
                frame_pattern="frames/frame_%06d.jpg",
                output_path="output.mp4",
                fps=20,
                frame_count=12,
                start_number=0,
            )

        command = run.call_args.args[0]
        self.assertIn("libx264", command)
        self.assertEqual(command[command.index("-colorspace") + 1], "bt709")
        self.assertEqual(command[command.index("-color_primaries") + 1], "bt709")
        self.assertEqual(command[command.index("-color_trc") + 1], "bt709")
        self.assertEqual(command[command.index("-color_range") + 1], "tv")
        self.assertEqual(command[command.index("-frames:v") + 1], "12")

    def test_downsample_transcode_preserves_bt709_tags(self):
        with mock.patch.object(segment.subprocess, "run") as run:
            segment._transcode_sdr_bt709_video(
                "input.mp4",
                "output.mp4",
                crf=20,
                fps=3,
            )

        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-vf") + 1], "fps=3")
        self.assertEqual(command[command.index("-colorspace") + 1], "bt709")
        self.assertEqual(command[command.index("-color_primaries") + 1], "bt709")
        self.assertEqual(command[command.index("-color_trc") + 1], "bt709")
        self.assertEqual(command[command.index("-color_range") + 1], "tv")


if __name__ == "__main__":
    unittest.main()
