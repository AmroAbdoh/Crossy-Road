"""Bound CPU worker counts so tiny policy updates do not contend with YOLO."""
def configure_runtime(config):
    import cv2
    import torch
    torch.set_num_threads(config.runtime.cpu_threads)
    cv2.setNumThreads(config.runtime.opencv_threads)
