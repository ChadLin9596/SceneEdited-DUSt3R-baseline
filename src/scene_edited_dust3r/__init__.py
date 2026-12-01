import os
import sys

_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(_dir, "dust3r"))

import gc
import torch
import numpy as np
import shutil
import tempfile

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# import .dust3r.dust3r.utils.path_to_croco  # noqa
from .dust3r.dust3r.utils import path_to_croco  # noqa

from .dust3r.dust3r.utils.device import to_numpy
from .dust3r.dust3r.model import AsymmetricCroCo3DStereo
from .dust3r.dust3r.image_pairs import make_pairs
from .dust3r.dust3r.utils.image import load_images
from .dust3r.dust3r.inference import inference
from .dust3r.dust3r.cloud_opt import global_aligner, GlobalAlignerMode

_model = None


def _get_model():

    global _model

    if _model is not None:
        return _model

    path = os.path.join(_dir, "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth")
    _model = AsymmetricCroCo3DStereo.from_pretrained(path)
    _model.to("cuda").eval()
    _model.eval()
    return _model


def _clear_model():

    global _model
    if _model is not None:
        del _model
        _model = None
        gc.collect()
        torch.cuda.empty_cache()


def get_reconstruction_from_image_files(
    files,
    image_size=512,
    verbose=False,
    device="cuda",
    scene_graph="complete",
    prefilter=None,
    symmetrize=True,
    niter=300,
    schedule="linear",
    cache_dir=None,
):

    output_imgs = load_images(
        folder_or_list=files,
        size=image_size,
        verbose=verbose,
    )

    pairs = make_pairs(
        output_imgs,
        scene_graph=scene_graph,
        prefilter=prefilter,
        symmetrize=symmetrize,
    )

    if cache_dir is None:
        cache_dir = tempfile.mkdtemp(prefix="dust3r_cache_")
    os.makedirs(cache_dir, exist_ok=True)

    model = _get_model()
    output = inference(pairs, model, device, batch_size=1, verbose=verbose)

    mode = GlobalAlignerMode.PairViewer
    if len(files) > 2:
        mode = GlobalAlignerMode.PointCloudOptimizer

    scene = global_aligner(output, device=device, mode=mode, verbose=verbose)

    lr = 0.01

    if mode == GlobalAlignerMode.PointCloudOptimizer:
        scene.compute_global_alignment(
            init="mst",
            niter=niter,
            schedule=schedule,
            lr=lr,
        )

    # basic
    imgs = scene.imgs
    intrinsics = to_numpy(scene.get_intrinsics())
    extrinsics = to_numpy(scene.get_im_poses())

    # dense info
    dense_depthmaps = to_numpy(scene.get_depthmaps())
    dense_pts3d = to_numpy(scene.get_pts3d())
    dense_confs = to_numpy([c for c in scene.im_conf])

    # fmt: off
    R = {
        # basic info
        "imgs": imgs,  # [(H, W, 3), (H, W, 3), ... (H, W, 3)]
        "intrinsics": intrinsics,  # (N, 3, 3)
        "extrinsics": extrinsics,  # (N, 4, 4),

        # dense info
        "dense_pts3d": dense_pts3d,  # [(H, W, 3), (H, W, 3), ..., (H, W, 3)]
        "dense_depthmaps": dense_depthmaps,  # [(H, W), (H, W), ..., (H, W)]
        "dense_confs": dense_confs,  # [(H, W), (H, W), ..., (H, W)]
    }
    # fmt: on

    shutil.rmtree(cache_dir)

    R["imgs"] = np.stack(R["imgs"])
    R["dense_pts3d"] = np.stack(R["dense_pts3d"])
    R["dense_depthmaps"] = np.stack(R["dense_depthmaps"])
    R["dense_confs"] = np.stack(R["dense_confs"])

    return R
