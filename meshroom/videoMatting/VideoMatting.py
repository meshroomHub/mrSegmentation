__version__ = "1.7"

import logging
import math
import os
from pathlib import Path
from typing import Optional

from pyalicevision import parallelization as avpar
from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL

logger = logging.getLogger("VideoMatting")


class ChunkCountParallelization(desc.Parallelization):
    """Split the node into at most 'maxChunks' chunks of consecutive frames."""
    def getSizes(self, node):
        size = node.size
        blockSize = max(1, math.ceil(size / max(1, node.maxChunks.value)))
        return blockSize, size, math.ceil(size / blockSize)


class VideoMatting(desc.Node):
    """
Matting node for video sequences.
"""
    size = avpar.DynamicViewsSize("input")
    parallelization = ChunkCountParallelization()
    gpu = lambda node: desc.Level.EXTREME if node.inferenceSize.value == 2048 else desc.Level.INTENSIVE

    category = "Masks/Matting"

    inputs = [
        desc.File(
            name="input",
            description="SfMData file.",
            value="",
        ),
        desc.BoolParam(
            name="maskInAlphaChannel",
            description="Mask In Alpha Channel.",
            value=False,
        ),
        desc.File(
            name="inputMask",
            label="Mask Folder",
            description="Folder containing the masks used as prompt.",
            value="",
            enabled=lambda node: not node.maskInAlphaChannel.value,
        ),
        desc.ChoiceParam(
            name="extensionMask",
            label="Mask File Extension",
            description="Input mask file extension.",
            value="exr",
            values=["exr", "png", "jpg"],
            exclusive=True,
            enabled=lambda node: not node.maskInAlphaChannel.value,
        ),
        desc.File(
            name="bboxesFile",
            label="Bounding Boxes File",
            description="File containing mask bounding boxes (.json).",
            value="",
        ),
        desc.ChoiceParam(
            name="inferenceSize",
            label="Inference Size Max",
            description="Maximum size of the largest image dimension for inference. Automatic resize if higher.",
            value=1024,
            values=[512, 640, 768, 896, 1024, 1576, 2048],
            exclusive=True,
        ),
        desc.IntParam(
            name="batchSize",
            description="Number of frames process simultaneously.",
            value=16,
        ),
        desc.IntParam(
            name="overlap",
            description="Number of overlaping frames between 2 consecutive batches. Must be lower than batch size.",
            value=2,
        ),
        desc.IntParam(
            name="maxChunks",
            label="Max Chunks",
            description="Maximum number of chunks the sequence is split into for parallel computation.\n"
                        "Each chunk reloads the model and recomputes one extra slice per object at each chunk boundary.",
            value=4,
            range=(1, 100, 1),
        ),
        desc.FloatParam(
            name="boxExtensionFactor",
            label="Bounding Box Extension Factor",
            description="Extension factor of bounding boxes containing binary masks.",
            value=1.1,
        ),
        desc.FloatParam(
            name="matteBlackPointLevel",
            description="Threshold below which a matte value is forced to 0.",
            value=0.012,
            exposed=False,
        ),
        desc.ChoiceParam(
            name="upsamplingFilter",
            description="Upsampling filter to be used if necessary depending on the inference size.",
            value="lanczos4",
            values=["lanczos4", "cubic", "linear"],
            exclusive=True,
        ),
        desc.BoolParam(
            name="blurMatte",
            description="Apply a 3x3 box blur on every mattes. This occurs after thresholding at the matte black point level.",
            value=True,
        ),
        desc.BoolParam(
            name="useGpu",
            label="Use GPU",
            description="Use GPU for computation if available.",
            value=True,
            invalidate=False,
        ),
        desc.BoolParam(
            name="outputCryptomatte",
            description="Generate exr images containing cryptomatte to encode the matting results.",
            value=False,
        ),
        desc.BoolParam(
            name="separateMergedCryptoLayer",
            label="Separate Merged Crypto Layer",
            description="Store the mattes of the merged prompts (ending with '-Full') in a dedicated cryptomatte layer 'cryptoObjectFull'.",
            value=False,
            enabled=lambda node: node.outputCryptomatte.value,
        ),
        desc.BoolParam(
            name="keepFilename",
            description="Keep the filename of the inputs for the outputs.",
            value=True,
        ),
        desc.ChoiceParam(
            name="extensionOut",
            label="Output File Extension",
            description="Output image file extension.\n"
                        "If unset, the output file extension will match the input's if possible.",
            value="exr",
            values=["exr", "png", "jpg"],
            exclusive=True,
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug).",
            value="info",
            values=VERBOSE_LEVEL,
            exclusive=True,
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Mattes Folder",
            description="Output path for the mattes.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="matte",
            description="Generated mattes.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + "." + attr.node.extensionOut.value,
        ),
        desc.File(
            name="cryptomatteFolder",
            label="Cryptomatte Folder",
            description="Output path for the cryptomattes.",
            value="{nodeCacheFolder}/cryptomattes",
            enabled=lambda node: node.outputCryptomatte.value,
        ),
        desc.File(
            name="cryptomatte",
            label="Cryptomatte",
            description="Cryptomatte embedded in EXR images.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/cryptomattes/cryptomatte_" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + ".exr",
            enabled=lambda node: node.outputCryptomatte.value,
        ),
    ]

    def _resolve_paths(self, input_path, mask_path, mask_ext, output_dir, keep_filename, output_ext):
        from pyalicevision import sfmData, camera
        from pyalicevision import sfmDataIO

        paths = []
        input_file_mask = None
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input path '{input_path}' does not exist.")
        if not Path(mask_path).exists():
            raise FileNotFoundError(f"Input path for masks '{mask_path}' does not exist.")
        from segmentationRDS.sfmData import isSfmDataFile
        if not isSfmDataFile(input_path):
            raise ValueError(f"Input path '{input_path}' is not a valid sfmData file.")

        av_data = sfmData.SfMData()
        if sfmDataIO.load(av_data, input_path, sfmDataIO.ALL) and os.path.isdir(output_dir):
            views = av_data.getViews()
            for view_id, view in views.items():
                input_file = view.getImage().getImagePath()
                frame_id = view.getFrameId()
                img_width = view.getImage().getWidth()
                img_height = view.getImage().getHeight()
                intrinsic = av_data.getIntrinsicSharedPtr(view.getIntrinsicId())
                pinhole = camera.Pinhole.cast(intrinsic)
                par = 1.0
                if pinhole is not None:
                    par = pinhole.getPixelAspectRatio()
                if keep_filename:
                    filename = Path(input_file).stem
                    if mask_path:
                        mask_filename = "colorMask_%PROMPT%_merged_" + str(filename)
                        input_file_mask = os.path.join(mask_path, "colorMasks", "merged", mask_filename + "." + mask_ext)
                    output_file_matte = os.path.join(output_dir, filename + "." + output_ext)
                    output_cryptomatte_path = os.path.join(output_dir, "cryptomattes", "cryptomatte_" + filename + ".exr")
                else:
                    if mask_path:
                        input_file_mask = os.path.join(mask_path, str(view_id) + "." + mask_ext)
                    output_file_matte = os.path.join(output_dir, str(view_id) + "." + output_ext)
                    output_cryptomatte_path = os.path.join(output_dir, "cryptomattes", "cryptomatte_" + str(view_id) + ".exr")
                paths.append((input_file, input_file_mask, frame_id, str(view_id), output_file_matte,
                              output_cryptomatte_path, img_width, img_height, par))
            paths.sort(key=lambda x: int(x[2]))

        return paths

    def _padx8_image(self, image):
        import numpy as np

        height, width = image.shape[:2]
        new_height = (height + 7) // 8 * 8
        new_width = (width + 7) // 8 * 8
        pad_height = new_height - height
        pad_width = new_width - width
        if pad_height == 0 and pad_width == 0:
            return image
        if image.ndim == 2:
            return np.pad(image, ((0, pad_height), (0, pad_width)), mode="constant", constant_values=0)
        return np.pad(image, ((0, pad_height), (0, pad_width), (0, 0)), mode="constant", constant_values=0)

    def _resize_image(self, image, max_size):
        import cv2

        height, width = image.shape[:2]
        scale = 1.0
        if max_size > 0:
            max_side = max(height, width)
            if max_side > max_size:
                scale = max_size / max_side

        if scale < 1.0:
            new_height = (int(height * scale) // 8) * 8
            new_width = (int(width * scale) // 8) * 8
            return "resize", cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        return "pad", self._padx8_image(image)

    def _restore_image_size(self, image, original_size, method, upsampling_filter="lanczos4"):
        import cv2

        original_width, original_height = original_size
        if method == "resize":
            interp = cv2.INTER_LANCZOS4 if upsampling_filter=="lanczos4" else cv2.INTER_CUBIC if upsampling_filter=="cubic" else cv2.INTER_LINEAR
            restored_image = cv2.resize(image, (original_width, original_height), interpolation=interp)
        else:
            restored_image = image[0:original_height, 0:original_width, :]
        return restored_image

    def _generate_time_slices(self, total_frames, batch_size, overlap):
        step = batch_size - overlap
        if step <= 0:
            overlap = batch_size - 1
            step = 1

        if total_frames <= batch_size:
            return [(0, total_frames)]

        time_slices = []
        pos = 0
        while pos < total_frames:
            end = min(pos + batch_size, total_frames)
            time_slices.append((pos, end))
            if end >= total_frames:
                break
            pos += step

        return time_slices

    def _check_lists_compatibility(self, list1, list2):
        if len(list1) != len(list2):
            raise ValueError("Lists have different size.")
        if len(list1) == 0:
            return 0, None
        for (arr1, arr2) in zip(list1, list2):
            if arr1.shape != arr2.shape:
                raise ValueError("List content doesn't match.")
        return len(list1), list1[0].shape

    def _read_exr_first_channel(self, path: str):
        import OpenImageIO as oiio
        import numpy as np

        inp = oiio.ImageInput.open(str(path))
        if not inp:
            raise RuntimeError(f"Cannot open EXR: {path}")
        try:
            arr = inp.read_image(format=oiio.FLOAT)  # float32, shape (h,w,nch) or (h,w)
            if arr is None:
                raise RuntimeError(f"Cannot read EXR: {path}")
        finally:
            inp.close()

        arr = np.asarray(arr)
        if arr.ndim == 2:
            return arr.astype(np.float32, copy=False)
        return arr[..., 0].astype(np.float32, copy=False)

    def _update_top4_inplace(self, ids4, cov4, roi_id, roi_cov, eps: float = 1e-8):
        """
        ids4, cov4: (h,w,4) views into global buffers
        roi_id: float32 cryptomatte id
        roi_cov: (h,w) float32 mask values (non-binary ok)
        Keeps top-4 by coverage per pixel (in descending order).
        """
        import numpy as np

        m = roi_cov > eps
        if not np.any(m):
            return

        c = roi_cov[m]

        c0 = cov4[..., 0][m]; i0 = ids4[..., 0][m]
        c1 = cov4[..., 1][m]; i1 = ids4[..., 1][m]
        c2 = cov4[..., 2][m]; i2 = ids4[..., 2][m]
        c3 = cov4[..., 3][m]; i3 = ids4[..., 3][m]

        gt0 = c > c0
        if np.any(gt0):
            c3[gt0], i3[gt0] = c2[gt0], i2[gt0]
            c2[gt0], i2[gt0] = c1[gt0], i1[gt0]
            c1[gt0], i1[gt0] = c0[gt0], i0[gt0]
            c0[gt0], i0[gt0] = c[gt0],  roi_id

        mid1 = (~gt0) & (c > c1)
        if np.any(mid1):
            c3[mid1], i3[mid1] = c2[mid1], i2[mid1]
            c2[mid1], i2[mid1] = c1[mid1], i1[mid1]
            c1[mid1], i1[mid1] = c[mid1],  roi_id

        mid2 = (~gt0) & (~mid1) & (c > c2)
        if np.any(mid2):
            c3[mid2], i3[mid2] = c2[mid2], i2[mid2]
            c2[mid2], i2[mid2] = c[mid2],  roi_id

        low = (~gt0) & (~mid1) & (~mid2) & (c > c3)
        if np.any(low):
            c3[low], i3[low] = c[low], roi_id

        cov4[..., 0][m] = c0; ids4[..., 0][m] = i0
        cov4[..., 1][m] = c1; ids4[..., 1][m] = i1
        cov4[..., 2][m] = c2; ids4[..., 2][m] = i2
        cov4[..., 3][m] = c3; ids4[..., 3][m] = i3

    def _build_cryptomatte_for_frame_top4(self, frame: int,
                                         mask_infos,
                                         out_path: str,
                                         crypto_layer_name: str,
                                         H: int, W: int, par: float,
                                         preview_rgb = None,
                                         eps: float = 1e-8,
                                         clamp01: bool = True,
                                         normalize_if_sum_gt_1: bool = True,
                                         merged_layer_name: Optional[str] = None):
        """
        Builds top-4 cryptomatte buffers (H,W,4) by reading ROIs for the given frame.
        objectName_objectId is unique per frame => one ROI per object.
        If merged_layer_name is set, the ROIs of the merged prompts (ending with '-Full') are stored in this layer.
        """
        import numpy as np
        from segmentationRDS import image, bboxUtils

        layer_names = [crypto_layer_name] + ([merged_layer_name] if merged_layer_name else [])
        layers = {name: {"ids4": np.zeros((H, W, 4), dtype=np.float32),
                         "cov4": np.zeros((H, W, 4), dtype=np.float32),
                         "manifest": {}}
                  for name in layer_names}

        for mi in mask_infos:
            if mi["frame"] != frame:
                continue

            obj_name = mi["obj_name"]
            obj_id = mi["obj_id"]
            x1 = mi["x1"]
            y1 = mi["y1"]
            x2 = mi["x2"]
            y2 = mi["y2"]
            path = mi["path"]

            key = f"{obj_name}_{obj_id}"
            layer = layers[merged_layer_name if merged_layer_name and obj_name.endswith("-Full") else crypto_layer_name]

            # bounds check (0-based, exclusive upper bounds)
            if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                raise ValueError(f"ROI out of bounds: {path} ROI={(x1,x2,y1,y2)} frame={(W,H)}")

            # id + manifest
            f32_hash, hex_val, _ = image.hash_name(key)
            roi_id = np.float32(f32_hash)
            layer["manifest"][key] = hex_val

            roi = self._read_exr_first_channel(str(path))
            if roi.shape != (y2 - y1, x2 - x1):
                raise ValueError(f"Mask dims mismatch: {path} expected {(y2 - y1, x2 - x1)} got {roi.shape}")

            x1p, y1p, x2p, y2p = bboxUtils.box_to_source([x1, y1, x2, y2], par)
            y1p = min(y1p, H)
            y2p = min(y2p, H)
            if (y2p - y1p) != (y2 - y1):
                get_y = (y1p + np.arange(y2p - y1p) + 0.5) * (1.0 / par) - y1
                idxs_y = np.clip(get_y.astype(np.int32), 0, y2 - y1 - 1)
                roi = roi[idxs_y]

            roi_cov = roi
            if clamp01:
                roi_cov = np.clip(roi_cov, 0.0, 1.0)

            # update only the ROI window
            ids_roi = layer["ids4"][y1p:y2p, x1p:x2p, :]
            cov_roi = layer["cov4"][y1p:y2p, x1p:x2p, :]

            self._update_top4_inplace(ids_roi, cov_roi, roi_id, roi_cov.astype(np.float32, copy=False), eps=eps)

            os.remove(path)

        if normalize_if_sum_gt_1:
            # Layers are independent: each one is normalized separately
            for layer in layers.values():
                s = layer["cov4"].sum(axis=2, keepdims=True)
                den = np.maximum(s, 1.0)  # s<1 => den=1, donc cov4 inchangé
                layer["cov4"] = (layer["cov4"] / den).astype(np.float32, copy=False)

        if preview_rgb.shape[0] != H:
            get_y = (np.arange(H) + 0.5) * (1.0 / par)
            idxs_y = np.clip(get_y.astype(np.int32), 0, preview_rgb.shape[0] - 1)
            preview_rgb = preview_rgb[idxs_y]

        image.writeCryptomatteLayers(out_path, W, H, par,
                                     [(name, layer["manifest"], layer["ids4"], layer["cov4"]) for name, layer in layers.items()],
                                     preview_rgb)

    def processChunk(self, chunk):
        from segmentationRDS import image, bboxUtils, videoMattingUtils

        import copy
        import cv2
        import numpy as np
        import torch
        from pyalicevision import image as avimg
        import OpenImageIO as oiio
        import re

        try:
            logger.setLevel(chunk.node.verboseLevel.value.upper())

            if not chunk.node.input:
                logger.warning("Nothing to segment.")
                return

            logger.info("Chunk range from {} to {}".format(chunk.range.start, chunk.range.last))

            chunk_image_paths = self._resolve_paths(chunk.node.input.value,
                                                    chunk.node.inputMask.value, chunk.node.extensionMask.value,
                                                    chunk.node.output.value, chunk.node.keepFilename.value,
                                                    chunk.node.extensionOut.value)

            os.makedirs(chunk.node.output.value, exist_ok=True)
            if chunk.node.outputCryptomatte.value:
                os.makedirs(chunk.node.cryptomatteFolder.value, exist_ok=True)

            device = torch.device("cuda") if torch.cuda.is_available() and chunk.node.useGpu.value else torch.device("cpu")
            model_path = os.getenv("VIDEOMATTING_SR_MODELS_PATH")
            if not model_path:
                raise EnvironmentError("VIDEOMATTING_SR_MODELS_PATH is not set; it must point to the folder containing the same VideoMatting model files as the ones used in SammieRoto2.")

            try:
                pipeline = videoMattingUtils.VideoInferencePipeline(
                    base_model_path=model_path,
                    unet_checkpoint_path=model_path,
                    weight_dtype=torch.float16,
                    device=str(device),
                    enable_model_cpu_offload=False, # Not much benefit here, since the vae is a small model
                    vae_encode_chunk_size=1,        # Process VAE in small chunks, increasing doesnt help anything
                    attention_mode="auto",          # Use xformers if available, else SDPA
                    enable_vae_tiling=False,        # Tiling VAE is not worth it
                    enable_vae_slicing=True,        # Process VAE one image at a time
                )
                logger.info(f"Loaded VideoMatting model to {device}.")
            except Exception as err:
                raise ValueError(f"Error loading VideoMatting pipeline: {err}.")

            metadata_deep_model_base = {
                "Meshroom:mrSegmentation:DeepModelName": "VideoMatting",
                "Meshroom:mrSegmentation:DeepModelVersion": "0.1",
                "Meshroom:mrSegmentation:NodeVersion": "VideoMatting-" + __version__
            }

            # bboxes.json decoding
            json_path = chunk.node.bboxesFile.value
            if not os.path.exists(json_path):
                raise FileNotFoundError("No file containing bounding boxes provided.")
            
            batch_size = chunk.node.batchSize.value
            overlap = chunk.node.overlap.value
            if batch_size <= 0 or overlap <= 0 or overlap >= batch_size:
                raise ValueError("batchSize must be positive and overlap must satisfy 0 <= overlap < batch_size.")

            frame_w = chunk_image_paths[0][6]
            frame_h = chunk_image_paths[0][7]
            par = chunk_image_paths[0][8]
            paths_by_frame = {image_path[2]: image_path for image_path in chunk_image_paths}
            # Frames written by this chunk; slices crossing its boundaries are also computed by the neighbour chunk
            # Empty range (blockSize 0) when multi-chunks are disabled: process the whole sequence
            start, last = (chunk.range.start, chunk.range.last) if chunk.range.blockSize else (0, len(chunk_image_paths) - 1)
            range_image_paths = chunk_image_paths[start:last + 1]
            range_start = range_image_paths[0][2]
            range_last = range_image_paths[-1][2]
            exp_factor = chunk.node.boxExtensionFactor.value
            bboxes = bboxUtils.extract_tracking_with_slices(json_path, frame_w, frame_h, batch_size, overlap, exp_factor, par)

            # Keyed by SfM frame ID, like the tracking boxes that fill it
            metadata_boxes = {image_path[2]: {} for image_path in chunk_image_paths}

            logger.debug(f"bboxes.keys() = {bboxes.keys()}")
            prompts = [key.rsplit('_', 1)[0] for key in bboxes.keys()]
            metadata_deep_model_base["Meshroom:mrSegmentation:Prompt"] = ";".join(list(dict.fromkeys(prompts)))
            if chunk.node.outputCryptomatte.value and chunk.node.separateMergedCryptoLayer.value \
                    and not any(prompt.endswith("-Full") for prompt in prompts):
                logger.warning("No merged prompt (ending with '-Full') found: the cryptomatte layer 'cryptoObjectFull' will be empty.")

            full_alpha = {}
            masks_by_frame = {}
            img, h_ori, w_ori, p_a_r, orientation = image.loadImage(str(chunk_image_paths[0][0]), True)
            source_info = {"h_ori": h_ori, "w_ori": w_ori, "PAR": p_a_r, "orientation": orientation}
            for image_path in range_image_paths:
                full_alpha[image_path[2]] = np.zeros_like(img)
                masks_by_frame[int(image_path[2])] = []

            color_palette = image.paletteGenerator()

            for key, frame_chunks in bboxes.items():
                if "_" in key:
                    text_prompt, obj_id = key.rsplit('_', 1)
                else:
                    text_prompt, obj_id = key, "0"
                logger.info(f"key = {key} ; text prompt = {text_prompt} ; obj_id = {obj_id}")

                for frame_chunk in frame_chunks:
                    logger.info(f"frame_chunk:\n{frame_chunk}")
                    logger.debug(f"{frame_chunk.slices}")

                    total_frames = frame_chunk.end_frame - frame_chunk.start_frame + 1
                    time_slices = self._generate_time_slices(total_frames, batch_size, overlap)
                    logger.debug(f"time_slices = {time_slices}")

                    previous_alphas = {}

                    for slice_idx, (slice_start, slice_end) in enumerate(time_slices):
                        start_frame_id = frame_chunk.start_frame + slice_start
                        stop_frame_id = frame_chunk.start_frame + slice_end
                        if stop_frame_id <= range_start or start_frame_id > range_last:
                            continue
                        logger.info(f"slice #{slice_idx}/{len(time_slices)-1}: processing frames [{start_frame_id}, {stop_frame_id}[")
                        cond_frames = []
                        mask_frames = []
                        for frame_id, box in frame_chunk.slices[slice_idx].items():
                            if start_frame_id <= frame_id < stop_frame_id:
                                img, h_ori, w_ori, _, orientation = image.loadImage(str(paths_by_frame[frame_id][0]),
                                                                                    True, True, True, chunk.node.maskInAlphaChannel.value)
                                x1, y1, x2, y2 = bboxUtils.box_to_display(box, source_info["PAR"])
                                img_buf = oiio.ImageBuf(img[:,:,0:3])
                                img_buf = oiio.ImageBufAlgo.crop(img_buf, roi=oiio.ROI(x1, x2, y1, y2))
                                img_crop = img_buf.get_pixels(format=oiio.FLOAT)
                                method, frame = self._resize_image(img_crop, chunk.node.inferenceSize.value)
                                resized_h, resized_w = frame.shape[:2]

                                if chunk.node.maskInAlphaChannel.value:
                                    if img.shape[2] == 4:
                                        a = (img[:,:,3] > 0.1).astype(np.float32)
                                        alpha = np.stack([a, a, a], axis=-1).astype(np.float32)
                                        img_buf = oiio.ImageBuf(alpha)
                                    else:
                                        raise ValueError("No alpha channel in source image, mask cannot be extracted.")
                                else:
                                    mask_path = str(paths_by_frame[frame_id][1])
                                    mask_path = mask_path.replace("%PROMPT%", text_prompt)
                                    color_mask = True
                                    if not os.path.exists(mask_path):
                                        mask_path = mask_path.replace("merged", "fwd")
                                        if not os.path.exists(mask_path):
                                            mask_path = mask_path.replace(f"colorMasks/fwd/colorMask_{text_prompt}_fwd_", "")
                                            color_mask = False
                                            if not os.path.exists(mask_path):
                                                # search a file in the mask folder ending with ".####.ext"
                                                # where #### is the frame number and ext the mask extension
                                                frame_str = str(frame_id).zfill(4)
                                                pattern = re.compile(rf'\.{frame_str}\.{re.escape(chunk.node.extensionMask.value)}$', re.IGNORECASE)
                                                for file in Path(chunk.node.inputMask.value).iterdir():
                                                    if file.is_file():
                                                        if pattern.search(file.name):
                                                            mask_path = str(file)
                                                            break

                                    mask, _, _, _, _ = image.loadImage(mask_path, True, True, False)
                                    img_buf = oiio.ImageBuf(mask)
                                    if color_mask:
                                        mask_uint8 = np.rint(np.clip(mask * 255, 0, 255)).astype(np.uint8)
                                        color_index = 0 if obj_id=="" else int(obj_id)
                                        color_palette.generate_palette(color_index + 1)
                                        tgt = color_palette.at(color_index)
                                        mask_id = np.zeros_like(img, dtype=np.float32)
                                        mask_id[(mask_uint8 == tgt).all(axis = -1)] = [1.0, 1.0, 1.0]
                                        img_buf = oiio.ImageBuf(mask_id)

                                img_buf = oiio.ImageBufAlgo.crop(img_buf, roi=oiio.ROI(x1, x2, y1, y2))
                                img_crop = img_buf.get_pixels(format=oiio.FLOAT)
                                if method == "resize":
                                    img_buf = oiio.ImageBuf(img_crop)
                                    img_crop_resized = oiio.ImageBufAlgo.resample(img_buf, interpolate=False, roi=oiio.ROI(0, resized_w, 0, resized_h, 0, 1, 0, 3))
                                    mask = img_crop_resized.get_pixels(format=oiio.FLOAT)
                                else:
                                    img_crop = img_buf.get_pixels(format=oiio.FLOAT)
                                    mask = self._padx8_image(img_crop)

                                cond_frames.append(frame)
                                mask_frames.append(mask)

                        nb_frames, shape = self._check_lists_compatibility(cond_frames, mask_frames)
                        logger.info(f"slice_idx = {slice_idx} ; {nb_frames} frames ; shape = {shape} ; method = {method}")

                        try:
                            with torch.amp.autocast('cuda', enabled=False):
                                output_frames = pipeline.run(cond_frames=cond_frames, mask_frames=mask_frames, seed=42)
                        except Exception as ex:
                            logger.error(f"Error in VideoMatting inference at slice {slice_idx}: {ex}")
                            raise

                        for frame_id, box in sorted(frame_chunk.slices[slice_idx].items()):
                            if not range_start <= frame_id <= range_last:
                                continue  # owned by another chunk; skipped before the overlap blend which needs the previous slice
                            if frame_id >= start_frame_id and frame_id < stop_frame_id:
                                frame_idx = frame_id - start_frame_id
                                x1, y1, x2, y2 = bboxUtils.box_to_display(box, source_info["PAR"])
                                box_w = x2 - x1
                                box_h = y2 - y1
                                output_frame = output_frames[frame_idx].copy()
                                curr_alpha = self._restore_image_size(output_frame, (box_w, box_h), method, chunk.node.upsamplingFilter.value)

                                if slice_idx > 0 and frame_idx < overlap:
                                    # Mixing with same frame in previous slice
                                    px1, py1, px2, py2 = bboxUtils.box_to_display(frame_chunk.slices[slice_idx - 1][frame_id], source_info["PAR"])
                                    cx1, cy1, cx2, cy2 = x1, y1, x2, y2
                                    ix1 = max(px1, cx1)
                                    iy1 = max(py1, cy1)
                                    ix2 = min(px2, cx2)
                                    iy2 = min(py2, cy2)
                                    prev_alpha_aligned = np.zeros_like(curr_alpha)
                                    if ix1 < ix2 and iy1 < iy2:
                                        src_x1, src_y1 = ix1 - px1, iy1 - py1
                                        src_x2, src_y2 = ix2 - px1, iy2 - py1
                                        dst_x1, dst_y1 = ix1 - cx1, iy1 - cy1
                                        dst_x2, dst_y2 = ix2 - cx1, iy2 - cy1
                                        prev_alpha_aligned[dst_y1:dst_y2, dst_x1:dst_x2, ...] = previous_alphas[frame_id][src_y1:src_y2, src_x1:src_x2, ...]
                                    
                                    new_weight = (frame_idx + 1) / (overlap + 1)
                                    alpha = (1.0 - new_weight) * prev_alpha_aligned + new_weight * curr_alpha

                                    del previous_alphas[frame_id]
                                else:
                                    alpha = curr_alpha

                                if frame_idx < batch_size - overlap or slice_idx == len(time_slices) - 1:
                                    alpha[alpha < chunk.node.matteBlackPointLevel.value] = 0.0
                                    if chunk.node.blurMatte.value:
                                        alpha = cv2.blur(alpha, (3, 3))
                                    # Matte reaching a crop side inside the image: the crop cuts the matte (box too small).
                                    full_h, full_w = full_alpha[frame_id].shape[:2]
                                    black_point = chunk.node.matteBlackPointLevel.value
                                    sides = {"left": (x1 > 0, alpha[:, :2]), "right": (x2 < full_w, alpha[:, -2:]),
                                             "top": (y1 > 0, alpha[:2]), "bottom": (y2 < full_h, alpha[-2:])}
                                    cut_sides = [side for side, (inside, band) in sides.items() if inside and band.max() > black_point]
                                    if cut_sides:
                                        logger.warning(f"Frame {frame_id}, {key}: matte cut by the crop on side(s) {cut_sides}, bounding box too small.")
                                    full_alpha[frame_id][y1:y2, x1:x2, :] += alpha
                                    if chunk.node.outputCryptomatte.value:
                                        obj_name = text_prompt.replace(" ", "_")
                                        roi_path = os.path.join(chunk.node.output.value,
                                                                f"{str(frame_id)}%{obj_name}%{obj_id}%{str(x1)}%{str(y1)}%{str(x2)}%{str(y2)}.exr")
                                        image.write_exr_hxwx1_float_lossless(roi_path, alpha[:,:,0])
                                        masks_by_frame[frame_id].append({"frame": int(frame_id),
                                                                        "obj_name": obj_name,
                                                                        "obj_id": obj_id,
                                                                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                                                        "path": roi_path})
                                else:
                                    previous_alphas[frame_id] = curr_alpha

            for key, frame_chunks in bboxes.items():
                if "_" in key:
                    text_prompt, obj_id = key.rsplit('_', 1)
                else:
                    text_prompt, obj_id = key, "0"
                for frame_chunk in frame_chunks:
                    for slice in frame_chunk.slices:
                        for frame_idx, box in sorted(slice.items()):
                            if text_prompt not in metadata_boxes[frame_idx]:
                                metadata_boxes[frame_idx][text_prompt] = {}
                            x1, y1, x2, y2 = box
                            bbox_str = str(x1) + ";" + str(y1)+ ";" + str(x2)+ ";" + str(y2)
                            metadata_boxes[frame_idx][text_prompt][text_prompt + "_" + str(obj_id)] = bbox_str

            for image_path in range_image_paths:
                frame_id = image_path[2]
                opt_write = avimg.ImageWriteOptions()
                opt_write.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)
                if Path(image_path[4]).suffix.lower() == ".exr":
                    opt_write.exrCompressionMethod(avimg.EImageExrCompression_stringToEnum("DWAA"))
                    opt_write.exrCompressionLevel(300)

                frame_metadata_deep_model = dict(metadata_deep_model_base)
                for _, bboxes in metadata_boxes[frame_id].items():
                    for k, box in bboxes.items():
                        frame_metadata_deep_model["Meshroom:mrSegmentation:" + k] = box
                alpha = np.clip(full_alpha[frame_id], 0, 1)
                image.writeImage(image_path[4], alpha, source_info["h_ori"], source_info["w_ori"], source_info["orientation"],
                                 source_info["PAR"], frame_metadata_deep_model, opt_write)
                
                if chunk.node.outputCryptomatte.value:
                    masks_infos = masks_by_frame.get(frame_id, [])
                    self._build_cryptomatte_for_frame_top4(frame_id,
                                                        masks_infos,
                                                        image_path[5],
                                                        "cryptoObject",
                                                        source_info["h_ori"], source_info["w_ori"], source_info["PAR"],
                                                        alpha,
                                                        merged_layer_name="cryptoObjectFull" if chunk.node.separateMergedCryptoLayer.value else None)

        finally:
            torch.cuda.empty_cache()
