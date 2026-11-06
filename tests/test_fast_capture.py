"""Native geometry/color and safe fallback for compressed framebuffer reads."""
import gzip
import struct
import unittest
from unittest.mock import Mock
import cv2
import numpy as np
from src.capture.screen_capture import ScreenCapture,decode_gzip_frame
from src.config import ControlConfig


class FastCaptureTests(unittest.TestCase):
    def packet(self,format_id=1,header_size=16):
        pixels=bytes((255,0,0,255,0,255,0,255))
        header=struct.pack("<3I",2,1,format_id)+(struct.pack("<I",1) if header_size==16 else b"")
        return gzip.compress(header+pixels)

    def test_old_and_new_android_headers_preserve_native_shape_and_rgb_colors(self):
        expected=np.array([[[0,0,255],[0,255,0]]],dtype=np.uint8)
        for header in (12,16):
            frame=decode_gzip_frame(self.packet(header_size=header))
            np.testing.assert_array_equal(frame,expected)

    def test_bgra_variant_preserves_blue_channel(self):
        frame=decode_gzip_frame(self.packet(format_id=5))
        np.testing.assert_array_equal(frame[0,0],[255,0,0])

    def test_invalid_gzip_truncated_pixels_and_unknown_format_are_rejected(self):
        for raw in (b"not gzip",gzip.compress(struct.pack("<4I",100,100,1,1)),self.packet(format_id=777)):
            with self.assertRaises(ValueError):decode_gzip_frame(raw)

    def test_unsupported_fast_capture_falls_back_once_without_changing_pixels(self):
        frame=np.full((16,24,3),(12,34,56),dtype=np.uint8)
        encoded=cv2.imencode(".png",frame)[1].tobytes()
        client=Mock()
        client.run.side_effect=[b"gzip unavailable",encoded,encoded]
        messages=[]
        capture=ScreenCapture(client,config=ControlConfig(capture_format="gzip"),status_callback=messages.append)
        np.testing.assert_array_equal(capture.capture(),frame)
        np.testing.assert_array_equal(capture.capture(),frame)
        self.assertTrue(capture.png_fallback)
        self.assertEqual(len(messages),1)
        self.assertIn("gzip",client.run.call_args_list[0].args[1])
        self.assertEqual(client.run.call_args_list[1].args,("exec-out","screencap","-p"))
        self.assertEqual(client.run.call_args_list[2].args,("exec-out","screencap","-p"))

    def test_successful_fast_capture_never_calls_png_or_sends_game_inputs(self):
        client=Mock()
        client.run.return_value=self.packet()
        capture=ScreenCapture(client,config=ControlConfig(capture_format="gzip"))
        self.assertEqual(capture.capture().shape,(1,2,3))
        client.run.assert_called_once_with("exec-out","screencap | gzip -1",timeout=15.0)


if __name__=="__main__":unittest.main()
