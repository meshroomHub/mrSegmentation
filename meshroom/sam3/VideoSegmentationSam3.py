__version__ = "2.0"

import logging
import os
from pathlib import Path
import struct

from pyalicevision import parallelization as avpar
from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL

logger = logging.getLogger("VideoSegmentationSam3")

class VideoSegmentationSam3(desc.Node):
    """
Based on the Segment Anything video predictor model 3, the node generates a binary mask, a colored mask and an exr cryptomatte
from a text prompt, a single bounding box or a set of positive and negative clicks (Clicks In/Out).

Text prompt and Clicks can be combined to refine results. For refinement, points must be associated to an existing submask.
In order to associate a point to a given submask, it must be colored with the submask's color.
"""

    size = avpar.DynamicViewsSize("input")
    gpu = desc.Level.EXTREME

    category = "Masks/Video Segmentation"

    image_paths = []

    inputs = [
        desc.File(
            name="input",
            description="SfMData file.",
            value="",
        ),
        desc.StringParam(
            name="prompt",
            description="What to segment, separated by point or one item per line.",
            value="person",
            semantic="multiline",
        ),
        desc.File(
            name="segmentationModelPath",
            label="Segmentation Model",
            description="Weights file for the segmentation model.",
            value="${RDS_SAM3_MODEL_PATH}",
        ),
        desc.BoolParam(
            name="combineFwdAndBwdSeg",
            label="Combine Forward and Backward Segmentation",
            description="Launch segmentation in both forward and backward directions and combine masks.",
            value=False,
        ),
        desc.BoolParam(
            name="timeSlicing",
            description="Enable time slicing by adding text prompt every N frames and by propagating forward on N frames.",
            value=False,
        ),
        desc.IntParam(
            name="sliceSize",
            description="Number of frames on which the mask is propagated.",
            value=16,
            enabled=lambda node: node.timeSlicing.value,
        ),
        desc.BoolParam(
            name="enableBonding",
            label="Enable Masks Bonding",
            description="Enable bonding where instances overlap.",
            value=True,
        ),
        desc.IntParam(
            name="bondingKernelSize",
            description="Kernel size for morphological processing applied for masks bonding.",
            value=11,
            range=(1, 255, 2),
            enabled=lambda node: node.enableBonding.value,
        ),
        desc.BoolParam(
            name="maskInvert",
            label="Invert Masks",
            description="Invert mask values. If selected, the pixels corresponding to the mask will be set to 0 instead of 255.",
            value=False,
        ),
        desc.BoolParam(
            name="outputCryptomatte",
            description="Generate exr images containing cryptomatte to encode the segmentation results.",
            value=False,
        ),
        desc.BoolParam(
            name="useGpu",
            label="Use GPU",
            description="Use GPU for computation if available.",
            value=True,
            invalidate=False,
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
        desc.ShapeList(
            name="positiveClicks",
            label="Positive Clicks",
            description="Prompt: Positive Clicks",
            shape=desc.Point2d(
                name="click",
                label="Click",
                description="Point.",
                keyable=True,
                keyType="viewId",
            ),
        ),
        desc.ShapeList(
            name="negativeClicks",
            label="Negative Clicks",
            description="Prompt: Negative Clicks",
            shape=desc.Point2d(
                name="click",
                label="Click",
                description="Point.",
                keyable=True,
                keyType="viewId",
            ),
        ),
        desc.Rectangle(
            name="boxPrompt",
            label="Box Prompt",
            description="Single bounding box used as initial prompt.",
            keyable=True,
            keyType="viewId"
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            description="Verbosity level (fatal, error, warning, info, debug).",
            value="info",
            values=VERBOSE_LEVEL,
            exclusive=True,
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Masks Folder",
            description="Output path for the masks.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="masks",
            description="Generated segmentation masks.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + "." + attr.node.extensionOut.value,
        ),
        desc.File(
            name="colorMasks",
            label="Colored Masks",
            description="Generated segmentation masks with color corresponding to item indexes.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/colorMask_" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + ".png",
        ),
        desc.File(
            name="cryptomatte",
            description="Cryptomatte embedded in exr images.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/cryptomatte_" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + ".exr",
            enabled=lambda node: node.outputCryptomatte.value,
        ),
    ]

    def prepare_masks_for_visualization(self, frame_to_output):
        # frame_to_obj_masks --> {frame_idx: {'output_probs': np.array,
        #                                     'out_obj_ids': np.array,
        #                                     'out_binary_masks': np.array}}
        for frame_idx, out in frame_to_output.items():
            _processed_out = {}
            for idx, obj_id in enumerate(out["out_obj_ids"].tolist()):
                if out["out_binary_masks"][idx].any():
                    _processed_out[obj_id] = out["out_binary_masks"][idx]
            frame_to_output[frame_idx] = _processed_out
        return frame_to_output

    def propagate_in_video(self, predictor, session_id, start_frame_idx=None,
                           max_frame_num_to_track=None, direction="both"):
        # we will just propagate from frame 0 to the end of the video
        outputs_per_frame = {}
        for response in predictor.handle_stream_request(
            request={"type": "propagate_in_video", "session_id": session_id, "propagation_direction": direction,
                     "start_frame_idx": start_frame_idx, "max_frame_num_to_track": max_frame_num_to_track}
        ):
            outputs_per_frame[response["frame_index"]] = response["outputs"]
        return outputs_per_frame

    def get_click_dict_with_view_id_as_key_from_shape(self, shapeList):
        click_dict_from_shape = {}
        shapes = shapeList.getShapesAsDict()
        if shapes:
            for sh in shapes:
                color = sh["properties"]["color"]
                for key in sh["observations"]:
                    x = sh["observations"][key]["x"]
                    y = sh["observations"][key]["y"]
                    pt = [x, y]
                    if key in click_dict_from_shape:
                        click_dict_from_shape[key].append((pt, color))
                    else:
                        click_dict_from_shape[key] = [(pt, color)]
        return click_dict_from_shape

    def normalize_click(self, click_xy, img_w, img_h, PAR, orientation):
        from segmentationRDS import image
        normalized_click = click_xy.copy()
        normalized_click[0], normalized_click[1] = image.fromRawToUsualOrientation(normalized_click[0],
                                                                                   normalized_click[1],
                                                                                   img_w,
                                                                                   img_h,
                                                                                   PAR,
                                                                                   orientation)
        normalized_click[0] /= img_w
        normalized_click[1] /= img_h
        return normalized_click

    def get_bbox_dict_with_view_id_as_key_from_shape(self, shape):
        bbox_dict_from_shape = {}
        sh = shape.getShapeAsDict()
        if sh:
            for key in sh["observations"]:
                xc = sh["observations"][key]["center"]["x"]
                yc = sh["observations"][key]["center"]["y"]
                w = sh["observations"][key]["size"]["width"]
                h = sh["observations"][key]["size"]["height"]
                bb = [xc - w/2, yc - h/2, w, h]
                if key in bbox_dict_from_shape:
                    bbox_dict_from_shape[key].append(bb)
                else:
                    bbox_dict_from_shape[key] = [bb]
        return bbox_dict_from_shape

    def normalize_bbox(self, bbox_xywh, img_w, img_h, PAR, orientation):
        import torch
        from segmentationRDS import image
        # Assumes bbox_xywh is in XYWH format
        if isinstance(bbox_xywh, list):
            assert (
                len(bbox_xywh) == 4
            ), "bbox_xywh list must have 4 elements. Batching not supported except for torch tensors."
            normalized_bbox = bbox_xywh.copy()
            normalized_bbox[0], normalized_bbox[1] = image.fromRawToUsualOrientation(normalized_bbox[0],
                                                                                     normalized_bbox[1],
                                                                                     img_w,
                                                                                     img_h,
                                                                                     PAR,
                                                                                     orientation)
            normalized_bbox[2], normalized_bbox[3] = image.fromRawToUsualOrientation(normalized_bbox[2],
                                                                                     normalized_bbox[3],
                                                                                     img_w,
                                                                                     img_h,
                                                                                     PAR,
                                                                                     orientation)
            normalized_bbox[0] /= img_w
            normalized_bbox[1] /= img_h
            normalized_bbox[2] /= img_w
            normalized_bbox[3] /= img_h
        else:
            assert isinstance(
                bbox_xywh, torch.Tensor
            ), "Only torch tensors are supported for batching."
            normalized_bbox = bbox_xywh.clone()
            assert (
                normalized_bbox.size(-1) == 4
            ), "bbox_xywh tensor must have last dimension of size 4."
            normalized_bbox[..., 0], normalized_bbox[..., 1] = image.fromRawToUsualOrientation(normalized_bbox[..., 0],
                                                                                               normalized_bbox[..., 1],
                                                                                               img_w,
                                                                                               img_h,
                                                                                               PAR,
                                                                                               orientation)
            normalized_bbox[..., 2], normalized_bbox[..., 3] = image.fromRawToUsualOrientation(normalized_bbox[..., 2],
                                                                                               normalized_bbox[..., 3],
                                                                                               img_w,
                                                                                               img_h,
                                                                                               PAR,
                                                                                               orientation)
            normalized_bbox[..., 0] /= img_w
            normalized_bbox[..., 1] /= img_h
            normalized_bbox[..., 2] /= img_w
            normalized_bbox[..., 3] /= img_h
        return normalized_bbox

    def hash_name(self, name):
        import mmh3
        import numpy as np
        hash_32 = mmh3.hash(name, seed=0) & 0xFFFFFFFF
        f32_val = np.frombuffer(struct.pack('<I', hash_32), dtype=np.float32)[0]
        f32_hex = hex(struct.unpack('<I', struct.pack('<f', f32_val))[0])[2:]
        return f32_val, f32_hex, hash_32


    def resolvePaths(self, node):
        input_path = node.input.value
        image_paths = get_image_paths_list(input_path)
        if len(image_paths) == 0:
            raise FileNotFoundError(f'No image files found in {input_path}')
        self.image_paths = image_paths


    def processChunk(self, chunk):
        import json
        from segmentationRDS import image, sam3Utils
        from sam3.model_builder import build_sam3_video_predictor
        import numpy as np
        import torch
        from pyalicevision import image as avimg
        from PIL import Image
        import OpenImageIO as oiio

        try:
            logger.setLevel(chunk.node.verboseLevel.value.upper())

            if not chunk.node.input:
                logger.warning("Nothing to segment")
                return
            if not chunk.node.output.value:
                return

            self.resolvePaths(chunk.node)
            logger.info("Chunk range from {} to {}".format(chunk.range.start, chunk.range.last))

            if not os.path.exists(chunk.node.output.value):
                os.mkdir(chunk.node.output.value)

            gpus_to_use = [torch.cuda.current_device()]
            video_predictor = build_sam3_video_predictor(checkpoint_path=chunk.node.segmentationModelPath.evalValue, gpus_to_use=gpus_to_use)

            pos_click_dict_from_shape = self.get_click_dict_with_view_id_as_key_from_shape(chunk.node.positiveClicks)
            neg_click_dict_from_shape = self.get_click_dict_with_view_id_as_key_from_shape(chunk.node.negativeClicks)
            pos_bbox_dict_from_shape = self.get_bbox_dict_with_view_id_as_key_from_shape(chunk.node.boxPrompt)

            prompt = chunk.node.prompt.value.splitlines()[0]

            metadata_deep_model = {}
            metadata_deep_model["Meshroom:mrSegmentation:DeepModelName"] = "SegmentAnything"
            metadata_deep_model["Meshroom:mrSegmentation:DeepModelVersion"] = "sam3-Video"
            metadata_deep_model["Meshroom:mrSegmentation:Prompt"] = prompt

            pil_images = []
            clicks = {}
            bboxes = {}

            color_palette = image.paletteGenerator()
            first_frame_id = self.image_paths[0][2]
            frame_number = len(self.image_paths)
            frame_idx_to_text_prompt_fwd = [0]
            frame_idx_to_text_prompt_bwd = [frame_number - 1]
            max_frame_num_to_track_fwd = None
            max_frame_num_to_track_bwd = None
            if chunk.node.timeSlicing.value:
                if chunk.node.sliceSize.value > 0 and chunk.node.sliceSize.value <= frame_number:
                    curr_frame_to_text_prompt_fwd = 0
                    curr_frame_to_text_prompt_bwd = frame_number - 1
                    max_frame_num_to_track_fwd = chunk.node.sliceSize.value - 1
                    max_frame_num_to_track_bwd = chunk.node.sliceSize.value
                    while curr_frame_to_text_prompt_fwd + chunk.node.sliceSize.value < frame_number:
                        curr_frame_to_text_prompt_fwd += chunk.node.sliceSize.value
                        frame_idx_to_text_prompt_fwd.append(curr_frame_to_text_prompt_fwd)
                    while curr_frame_to_text_prompt_bwd - chunk.node.sliceSize.value >= 0:
                        curr_frame_to_text_prompt_bwd -= chunk.node.sliceSize.value
                        frame_idx_to_text_prompt_bwd.append(curr_frame_to_text_prompt_bwd)

            logger.debug(f"frame_idx_to_text_prompt_fwd: {frame_idx_to_text_prompt_fwd}")
            logger.debug(f"frame_idx_to_text_prompt_bwd: {frame_idx_to_text_prompt_bwd}")

            for idx, _ in enumerate(self.image_paths):
                img, h_ori, w_ori, PAR, orientation = image.loadImage(str(self.image_paths[idx][0]), True)
                pil_images.append(Image.fromarray((255.0 * img).astype("uint8")))
                source_info = {"h_ori": h_ori, "w_ori": w_ori, "PAR": PAR, "orientation": orientation}

                view_id = self.image_paths[idx][1]
                if first_frame_id is None or self.image_paths[idx][2] is None:
                    frame_id = idx
                else:
                    frame_id = self.image_paths[idx][2] - first_frame_id

                objects = {}
                if view_id is not None and view_id in pos_click_dict_from_shape:
                    for pt in pos_click_dict_from_shape[view_id]:
                        color = (int(pt[1][1:3], 16), int(pt[1][3:5], 16), int(pt[1][5:], 16))
                        if color_palette.index(color) is None:
                            color_palette.add_color(color)
                        obj_id = color_palette.index(color)

                        if obj_id not in objects:
                            objects[obj_id] = [[], []]

                        p = self.normalize_click(pt[0], img.shape[1], img.shape[0], PAR, orientation)
                        objects[obj_id][0].append(p)
                        objects[obj_id][1].append(1)

                if view_id is not None and view_id in neg_click_dict_from_shape:
                    for pt in neg_click_dict_from_shape[view_id]:
                        color = (int(pt[1][1:3], 16), int(pt[1][3:5], 16), int(pt[1][5:], 16))
                        if color_palette.index(color) is None:
                            color_palette.add_color(color)
                        obj_id = color_palette.index(color)

                        if obj_id not in objects:
                            objects[obj_id] = [[], []]

                        p = self.normalize_click(pt[0], img.shape[1], img.shape[0], PAR, orientation)
                        objects[obj_id][0].append(p)
                        objects[obj_id][1].append(0)

                if len(objects) > 0:
                    clicks[frame_id] = objects

                if view_id is not None and str(view_id) in pos_bbox_dict_from_shape:
                    if frame_id not in bboxes:
                        bboxes[frame_id] = ([],[])
                    for bbox in pos_bbox_dict_from_shape[view_id]:
                        bbox = self.normalize_bbox(bbox, img.shape[1], img.shape[0], PAR, orientation)
                        bboxes[frame_id][0].append(bbox)
                        bboxes[frame_id][1].append(1)

            logger.debug(f"clicks = {clicks}")
            logger.debug(f"bboxes = {bboxes}")

            response = video_predictor.handle_request(
                request={"type": "start_session", "resource_path": pil_images}
            )
            session_id = response["session_id"]

            outputs_per_frame_fwd = {}
            for _, frame_idx in enumerate(frame_idx_to_text_prompt_fwd):
                video_predictor.handle_request(
                    request={"type": "add_prompt", "session_id": session_id,
                             "frame_index": frame_idx, "text": prompt}
                )
                outputs_per_frame_curr_fwd = self.propagate_in_video(video_predictor,
                                                                     session_id, frame_idx,
                                                                     max_frame_num_to_track_fwd,
                                                                     "forward")
                outputs_per_frame_fwd.update(outputs_per_frame_curr_fwd)

            logger.debug(f"Fwd keys: {outputs_per_frame_fwd.keys()}")

            video_predictor.handle_request(request={"type": "reset_session", "session_id": session_id})

            outputs_per_frame_bwd = {}
            if chunk.node.combineFwdAndBwdSeg.value:
                for _, frame_idx in enumerate(frame_idx_to_text_prompt_bwd):
                    video_predictor.handle_request(
                        request={"type": "add_prompt", "session_id": session_id,
                                 "frame_index": frame_idx, "text": prompt}
                    )
                    outputs_per_frame_curr_bwd = self.propagate_in_video(video_predictor,
                                                                         session_id,
                                                                         frame_idx,
                                                                         max_frame_num_to_track_bwd,
                                                                         "backward")
                    outputs_per_frame_bwd.update(outputs_per_frame_curr_bwd)
                logger.debug(f"Bwd keys: {outputs_per_frame_bwd.keys()}")

            outputs_per_frame_fwd = self.prepare_masks_for_visualization(outputs_per_frame_fwd)
            outputs_per_frame_bwd = self.prepare_masks_for_visualization(outputs_per_frame_bwd)

            video_predictor.handle_request(request={"type": "close_session", "session_id": session_id})

            for frame_id, masks in outputs_per_frame_fwd.items():
                mask_image = np.zeros_like(img)
                color_mask_image = np.zeros_like(img)
                if chunk.node.outputCryptomatte.value:
                    crypto_id = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
                    crypto_cov = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
                    crypto_zeros = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
                    manifest = {}

                if len(masks.keys()) > 0:
                    color_palette.generate_palette(max(masks.keys()) + 1)
                crypto_name = "object" if prompt == "" else prompt

                masks_list = list(masks.values())
                keys_list = list(masks.keys())

                if masks.keys():
                    if len(masks_list) > 1 and chunk.node.enableBonding.value:
                        ks = chunk.node.bondingKernelSize.value

                        # Generate list of colors corresponding to each mask
                        colors_list = []
                        for key in keys_list:
                            color = color_palette.at(int(key)) if color_palette.at(int(key)) is not None else [255, 255, 255]
                            colors_list.append(color)

                        # Call the unified helper to get BOTH matched outputs
                        bonded_bin, bonded_col = sam3Utils.bond_masks(
                            masks=masks_list,
                            colors=colors_list,
                            dilate_kernel_size=ks,
                            conflict_kernel_size=ks,
                            close_kernel_size=ks
                        )
                        mask_image[bonded_bin > 0] = [255, 255, 255]
                        color_mask_image = bonded_col / 255.0  # Normalize to [0.0, 1.0]
                    else:
                        # Fallback behavior when bonding is disabled or 1 mask exists
                        masks_stack = np.stack(masks_list, axis=0)
                        bool_mask = np.sum(masks_stack, axis=0) > 0
                        mask_image[bool_mask] = [255, 255, 255]

                        for key, mask in masks.items():
                            color = color_palette.at(int(key)) if color_palette.at(int(key)) is not None else [255, 255, 255]
                            color_mask_image[mask] = [x / 255.0 for x in color]

                    # Generate Cryptomatte metadata (always map to original masks)
                    for key, mask in masks.items():
                        if chunk.node.outputCryptomatte.value:
                            obj_name = f"{crypto_name}_{int(key)}"
                            f32_hash, hex_val, _ = self.hash_name(obj_name)
                            manifest[obj_name] = hex_val
                            crypto_id[mask] = f32_hash
                            crypto_cov[mask] = 1.0

                if frame_id in outputs_per_frame_bwd.keys():
                    bwd_masks = outputs_per_frame_bwd[frame_id]
                    if bwd_masks.keys():
                        bwd_masks_list = list(bwd_masks.values())
                        if len(bwd_masks_list) > 1 and chunk.node.enableBonding.value:
                            ks = chunk.node.bondingKernelSize.value
                            # Execute binary-only bonding
                            bonded_bin_bwd, _ = sam3Utils.bond_masks(
                                masks=bwd_masks_list,
                                colors=None,
                                dilate_kernel_size=ks,
                                conflict_kernel_size=ks,
                                close_kernel_size=ks
                            )
                            bool_mask = bonded_bin_bwd > 0
                        else:
                            bwd_masks_stack = np.stack(bwd_masks_list, axis=0)
                            bool_mask = np.sum(bwd_masks_stack, axis=0) > 0
                        mask_image[bool_mask] = [255, 255, 255]

                if chunk.node.outputCryptomatte.value:
                    spec = oiio.ImageSpec(img.shape[1], img.shape[0], 7, oiio.FLOAT)
                    spec.channelnames = (crypto_name + ".red", crypto_name + ".green", crypto_name + ".blue",
                                         crypto_name + "00.red", crypto_name + "00.green", crypto_name + "00.blue",
                                         crypto_name + "00.alpha")
                    _, _, h32 = self.hash_name(crypto_name)
                    crypto_key = f"{h32 & 0xFFFFFFFF:08x}"[:7]
                    spec.attribute(f"cryptomatte/{crypto_key}/name", crypto_name)
                    spec.attribute(f"cryptomatte/{crypto_key}/manifest", json.dumps(manifest))
                    spec.attribute(f"cryptomatte/{crypto_key}/hash", "MurmurHash3_32")
                    spec.attribute(f"cryptomatte/{crypto_key}/conversion", "uint32_to_float32")

                    if chunk.node.keepFilename.value:
                        cryptomatte_path = os.path.join(chunk.node.output.value, "cryptomatte_" +
                                                       str(Path(self.image_paths[frame_id][0]).stem) + ".exr")
                    else:
                        cryptomatte_path = os.path.join(chunk.node.output.value, "cryptomatte_" +
                                                       str(self.image_paths[frame_id][1]) + ".exr")

                    cryptomatte_img = oiio.ImageOutput.create(str(cryptomatte_path))
                    cryptomatte_img.open(cryptomatte_path, spec)
                    cryptomatte_data = np.dstack((crypto_zeros, crypto_zeros, crypto_zeros, crypto_id, crypto_cov,
                                                  crypto_zeros, crypto_zeros))
                    cryptomatte_img.write_image(cryptomatte_data)
                    cryptomatte_img.close()

                if chunk.node.maskInvert.value:
                    mask = (mask_image[:, :, 0:1] == 0).astype('float32')
                else:
                    mask = (mask_image[:, :, 0:1] > 0).astype('float32')
                logger.info(f"frame_id: {frame_id} - {self.image_paths[frame_id][0]}")

                if chunk.node.keepFilename.value:
                    output_file_mask = os.path.join(chunk.node.output.value, Path(self.image_paths[frame_id][0]).stem +
                                                  "." + chunk.node.extensionOut.value)
                    output_file_color_mask = os.path.join(chunk.node.output.value, "colorMask_" +
                                                       str(Path(self.image_paths[frame_id][0]).stem) + ".png")
                else:
                    output_file_mask = os.path.join(chunk.node.output.value, str(self.image_paths[frame_id][1]) + "." +
                                                  chunk.node.extensionOut.value)
                    output_file_color_mask = os.path.join(chunk.node.output.value, "colorMask_" +
                                                       str(self.image_paths[frame_id][1]) + ".png")

                opt_write = avimg.ImageWriteOptions()
                opt_write.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)
                if Path(output_file_mask).suffix.lower() == ".exr":
                    opt_write.exrCompressionMethod(avimg.EImageExrCompression_stringToEnum("DWAA"))
                    opt_write.exrCompressionLevel(300)

                image.writeImage(output_file_mask, mask, source_info["h_ori"], source_info["w_ori"],
                                 source_info["orientation"], source_info["PAR"], metadata_deep_model, opt_write)
                image.writeImage(output_file_color_mask, color_mask_image, source_info["h_ori"], source_info["w_ori"],
                                 source_info["orientation"], source_info["PAR"], metadata_deep_model, opt_write)

        finally:
            torch.cuda.empty_cache()


def get_image_paths_list(input_path):
    from pyalicevision import sfmData
    from pyalicevision import sfmDataIO

    image_paths = []

    from segmentationRDS.sfmData import isSfmDataFile
    if isSfmDataFile(input_path):
        if Path(input_path).exists():
            av_data = sfmData.SfMData()
            if sfmDataIO.load(av_data, input_path, sfmDataIO.ALL):
                views = av_data.getViews()
                for view_id, view in views.items():
                    image_paths.append((Path(view.getImage().getImagePath()), str(view_id), view.getFrameId()))

            image_paths.sort(key=lambda x: x[0])
    else:
        raise ValueError(f"Input path '{input_path}' is not a valid path (folder or sfmData file).")
    return image_paths
