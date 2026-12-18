__version__ = "2.4"

import logging
import os
from pathlib import Path
import re

from pyalicevision import parallelization as avpar
from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL

logger = logging.getLogger("VideoSegmentationSam3Text")

# SAM3 hot-start removes a new track that no detection matches for hotstart_unmatch_thresh (default 8) of its first
# hotstart_delay (15) frames: it drops real, partly occluded persons. 15 (max allowed, <= hotstart_delay) nearly
# disables that removal while keeping the duplicate removal (hotstart_dup_thresh). Set on the model attributes, which
# SAM3 reads at each frame (single GPU: the model lives in this process).
SAM3_HOTSTART_UNMATCH_THRESH = 15


def _sam3_accept_frame_tensor():
    """ SAM3 only takes PIL images (8-bit, resized by PIL). Also accept [(frames, h, w)]:
    frames is a (N, 3, image_size, image_size) tensor, already resized and normalized, h and w the source size. """
    from sam3.model import sam3_video_inference
    load = sam3_video_inference.load_resource_as_video_frames   # imported by name there: patch that module
    if getattr(load, "accepts_frame_tensor", False):
        return

    def load_with_tensor(resource_path, image_size, offload_video_to_cpu, **kwargs):
        if isinstance(resource_path, list) and isinstance(resource_path[0], tuple):
            frames, orig_height, orig_width = resource_path[0]
            assert frames.dim() == 4 and frames.shape[1:] == (3, image_size, image_size), "Expected (N, 3, S, S) frames"
            return (frames if offload_video_to_cpu else frames.cuda()), orig_height, orig_width
        return load(resource_path, image_size, offload_video_to_cpu, **kwargs)

    load_with_tensor.accepts_frame_tensor = True
    sam3_video_inference.load_resource_as_video_frames = load_with_tensor


def _sam3_reset_hotstart_counters_on_reverse(model):
    """ In a "both" propagation, SAM3 runs the backward pass with the hot-start counters of the forward pass, and in
    reverse every object born in the forward pass is back within the hot-start window. Persons tracked for 15+ forward
    frames are then removed at the first backward frames. Clear the unmatched and duplicate counters when the
    propagation turns backward, so the backward pass judges objects on its own frames. """
    process_hotstart = model._process_hotstart
    state = {"reverse": False}

    def process_hotstart_with_reset(**kwargs):
        if kwargs["reverse"] and not state["reverse"]:
            metadata = kwargs["rank0_metadata"]   # this frame's copy, kept by SAM3 for the next frames
            metadata["unmatched_frame_inds"].clear()
            metadata["overlap_pair_to_frame_inds"].clear()
            logger.debug(f"SAM3 hot-start counters reset at backward frame {kwargs['frame_idx']}")
        state["reverse"] = kwargs["reverse"]
        return process_hotstart(**kwargs)

    model._process_hotstart = process_hotstart_with_reset


class VideoSegmentationSam3Text(desc.Node):
    """
Based on the Segment Anything video predictor model 3, the node generates a binary mask, a colored mask and an exr
cryptomatte from a text prompt.
"""
    size = avpar.DynamicViewsSize("input")
    gpu = lambda node: desc.Level.EXTREME if node.useOnlyHighPowerGpu.value else desc.Level.INTENSIVE

    text_prompts = []
    image_paths = []

    category = "Masks/Video Segmentation"

    inputs = [
        desc.File(
            name="input",
            description="SfMData file.",
            value="",
        ),
        desc.StringParam(
            name="prompt",
            description="What to segment, one item per line.",
            value="person",
            semantic="multiline",
        ),
        desc.IntParam(
            name="referenceFrame",
            label="Reference Frame",
            description="Frame number where text prompting starts.\n"
                        "Segmentation is propagated from this frame to the last one, then from this frame back to the first one.\n"
                        "Before the reference frame, 'forward'/'backward' outputs are relative to the propagation direction\n"
                        "(i.e. going away from / coming back to the reference frame).\n"
                        "If the value is lower than the first frame number, the first frame is used.",
            value=0,
            range=(0, 100000, 1),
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
            description="Enable time slicing by adding text prompt every N frames and Propagating the masks over N frames.\n"
                        "Propagation is forward only by default, or both forward and backward when 'Combine Forward \n"
                        "and Backward Segmentation' is enabled.",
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
            label="Bonding Kernel Size",
            description="Kernel size for morphological processing applied for masks bonding.",
            value=11,
            range=(1, 255, 2),
            enabled=lambda node: node.enableBonding.value,
        ),
        desc.BoolParam(
            name="maskInvert",
            label="Invert Masks",
            description="Invert mask values.\n"
                        "If selected, the pixels corresponding to the mask will be set to 0 instead of 255.",
            value=False,
        ),
        desc.BoolParam(
            name="outputCryptomatte",
            description="Generate exr images containing cryptomatte to encode the segmentation results.",
            value=False,
        ),
        desc.BoolParam(
            name="outputColorMasks",
            description="Generate colored masks where colors are linked with object Ids.",
            value=False,
        ),
        desc.BoolParam(
            name="useOnlyHighPowerGpu",
            label="Use Only High Power GPU",
            description="Set GPU power requirement.",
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
            name="bboxesFile",
            label="Bounding Boxes File",
            description="Output json file containing mask bounding boxes.",
            value="{nodeCacheFolder}/bboxes.json",
        ),
        desc.File(
            name="masks",
            description="Generated segmentation masks.",
            semantic="image",
            value=lambda attr: "{nodeCacheFolder}/" + ("<FILESTEM>" if attr.node.keepFilename.value else "<VIEW_ID>") + "." + attr.node.extensionOut.value,
        ),
        desc.File(
            name="colorMasksFwdFolder",
            label="Colored Masks Forward Folder",
            description="Output path for the color masks resulting from forward tracking results.",
            value="{nodeCacheFolder}/colorMasks/fwd",
            enabled=lambda node: node.outputColorMasks.value,
        ),
        desc.File(
            name="colorMasksFwd",
            label="Colored Masks Forward",
            description="Colored segmentation masks resulting from forward propagation.\n"
                        "Colors correspond to instance indexes.",
            semantic="image",
            value=None,
            enabled=lambda node: node.outputColorMasks.value,
        ),
        desc.File(
            name="colorMasksBwdFolder",
            label="Colored Masks Backward Folder",
            description="Output path for the color masks resulting from backward tracking results.",
            value="{nodeCacheFolder}/colorMasks/bwd",
            enabled=lambda node: node.outputColorMasks.value and node.combineFwdAndBwdSeg.value,
        ),
        desc.File(
            name="colorMasksBwd",
            label="Colored Masks Backward",
            description="Colored segmentation masks resulting from backward propagation.\n"
                        "Colors correspond to instance indexes.",
            semantic="image",
            value=None,
            enabled=lambda node: node.outputColorMasks.value and node.combineFwdAndBwdSeg.value,
        ),
        desc.File(
            name="colorMasksMergedFolder",
            label="Colored Masks Merged Folder",
            description="Output path for the color masks resulting from merging forward and backward tracking results.",
            value="{nodeCacheFolder}/colorMasks/merged",
            enabled=lambda node: node.outputColorMasks.value and node.combineFwdAndBwdSeg.value,
        ),
        desc.File(
            name="colorMasksMerged",
            label="Colored Masks Merged",
            description="Colored segmentation masks resulting from merging forward and backward propagation.\n"
                        "Colors correspond to instance indexes.",
            semantic="image",
            value=None,
            enabled=lambda node: node.outputColorMasks.value and node.combineFwdAndBwdSeg.value,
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
            description="Cryptomatte embedded in EXR images resulting from merged result if available, else from forward propagation only.",
            semantic="image",
            value=None,
            enabled=lambda node: node.outputCryptomatte.value,
        ),
    ]

    def _build_output_path(self, node, frame_id, prefix, extension):
        """ Constructs an absolute output filepath based on the preferred naming methods. """
        if node.keepFilename.value:
            path = str(Path(self.image_paths[frame_id][0]).stem)
        else:
            path = str(self.image_paths[frame_id][1])
        return os.path.join(node.output.value, prefix + path + extension)

    def _update_global_ids(self, results, prev_overlap, next_id, color_palette):
        """ Assigns global tracking IDs and expands the color palette. """
        from segmentationRDS import sam3Utils

        updated_res, next_prev_overlap, updated_id = sam3Utils.assign_global_ids(
            results,
            prev_overlap,
            next_id,
            similarity_threshold=0.4,
            use_mask=True,
        )
        color_palette.generate_palette(updated_id + 1)
        return updated_res, next_prev_overlap, updated_id

    def _slice_track(self, track_data, start, end):
        """ Helper to slice tracking dictionaries between frame bounds. """
        return {k: v for k, v in track_data.items() if start <= k <= end}

    def _get_tracking_config(self, node, frame_number):
        """ Determines directional limits, frame step intervals and slicing logic. """
        frame_idx_to_text_prompt = [0]
        max_frame_num_to_track = None
        track_dir = "forward"

        # Construct frame sequence intervals if time slicing is active
        if node.timeSlicing.value:
            max_frame_num_to_track = node.sliceSize.value
            curr_frame_to_text_prompt = 0
            while curr_frame_to_text_prompt + node.sliceSize.value < frame_number:
                curr_frame_to_text_prompt += node.sliceSize.value
                frame_idx_to_text_prompt.append(curr_frame_to_text_prompt)

        if node.combineFwdAndBwdSeg.value:
            track_dir = "both"
            if frame_idx_to_text_prompt[-1] < frame_number - 1 or frame_number == 1:
                frame_idx_to_text_prompt.append(frame_number - 1)

        return frame_idx_to_text_prompt, max_frame_num_to_track, track_dir

    def _load_source_images(self, model):
        """ Loads input images as SAM3 input frames (float, resized and normalized), generates baseline empty masks,
        and indexes camera dimensions. """
        from segmentationRDS import image
        import numpy as np
        import OpenImageIO as oiio
        import torch

        size = model.image_size
        mean = np.asarray(model.image_mean, dtype=np.float32)
        std = np.asarray(model.image_std, dtype=np.float32)
        # SAM3 squashes the frames to size x size (aspect ratio not kept), in float16 like SAM3's own loader
        frames = torch.empty((len(self.image_paths), 3, size, size), dtype=torch.float16)
        mask_images = []
        source_info = None

        for idx, path_data in enumerate(self.image_paths):
            img, h_ori, w_ori, par, orientation = image.loadImage(str(path_data[0]), True)
            # Filtered (antialiased) float resize, no 8-bit round trip. Catmull-Rom = PIL's default bicubic.
            # Clamp again: the filter negative lobes overshoot [0, 1] slightly.
            small = oiio.ImageBufAlgo.resize(oiio.ImageBuf(img), filtername="catmull-rom",
                                             roi=oiio.ROI(0, size, 0, size, 0, 1, 0, 3)).get_pixels(oiio.FLOAT)
            small = (np.clip(small[..., :3], 0.0, 1.0) - mean) / std
            frames[idx] = torch.from_numpy(small).permute(2, 0, 1)

            # Store source dimensions from the first image (assumed uniform)
            if idx == 0:
                source_info = {
                    "h_ori": h_ori,
                    "w_ori": w_ori,
                    "PAR": par,
                    "orientation": orientation,
                    "shape": img.shape,
                    "dtype": img.dtype
                }
            # Only "mask > 0" is written at the end, so a bool accumulator is enough (4x smaller than float32)
            mask_images.append(np.zeros((*img.shape[:2], 1), dtype=bool))

        return frames, mask_images, source_info

    def _export_direction_masks(
        self,
        node,
        order,
        frame_range,
        direction_name,
        direction_results,
        text_prompt,
        color_palette,
        source_info,
        state,
        metadata_deep_model
    ):
        """ Helper to process results, draw color masks, generate cryptomatte, and save outputs.
        frame_range and direction_results use sequence-local indexes; order maps them to self.image_paths indexes. """
        from pyalicevision import image as avimg
        from segmentationRDS import image, sam3Utils
        import numpy as np

        prefix_map = {
            "forward": "fwd",
            "backward": "bwd",
            "merged": "merged"
        }
        dir_prefix = prefix_map[direction_name]

        ext_map = {
            "forward": ".exr" if not node.combineFwdAndBwdSeg.value else ".png",
            "backward": ".png",
            "merged": ".exr"
        }
        color_mask_ext = ext_map[direction_name]

        mask_images = state["mask_images"]
        boxes = state["boxes"]
        metadata_boxes = state["metadata_boxes"]

        is_definitive = (
            (node.combineFwdAndBwdSeg.value and direction_name == "merged") or
            (not node.combineFwdAndBwdSeg.value and direction_name == "forward")
        )

        crypto_name = "cryptoObject" if text_prompt == "" else text_prompt.replace(" ", "_")

        output_crypto = node.outputCryptomatte.value and is_definitive
        par_is_one = source_info["shape"][0] == source_info["h_ori"]
        if output_crypto and not par_is_one:
            get_y = (np.arange(source_info["h_ori"]) + 0.5) * (1.0 / source_info["PAR"])
            idxs_y = np.clip(get_y.astype(np.int32), 0, source_info["shape"][0] - 1)

        for local_id in frame_range:
            frame_id = order[local_id]
            frame_key = self.image_paths[frame_id][2]
            color_mask_image = np.zeros(source_info["shape"], dtype=source_info["dtype"])

            if frame_key not in boxes[text_prompt][direction_name]:
                boxes[text_prompt][direction_name][frame_key] = {}

            if output_crypto:
                crypto_id = np.zeros((source_info["h_ori"], source_info["w_ori"]), dtype=np.float32)
                crypto_cov = np.zeros((source_info["h_ori"], source_info["w_ori"]), dtype=np.float32)
                manifest = {}

            # Get detections for current frame (if any)
            frame_detections = direction_results.get(local_id, {})

            # Bonding recomputes the color mask and the global mask, so they are only computed here without it
            bond = len(frame_detections) > 1 and node.enableBonding.value

            masks = []
            colors = []
            for key, mask_box_prob in frame_detections.items():
                mask = mask_box_prob["mask"]
                masks.append(mask.squeeze())

                # Draw visual color mask
                color = color_palette.at(int(key)) if color_palette.at(int(key)) is not None else [255, 255, 255]
                color_normalized = [x / 255.0 for x in color]
                colors.append(color_normalized)
                if not bond:
                    color_mask_image[mask] = color_normalized

                # Generate IDs and hash structures for cryptomatte EXRs
                if output_crypto:
                    obj_name = f"{crypto_name}_{int(key)}"
                    f32_hash, hex_val, _ = image.hash_name(obj_name)
                    manifest[obj_name] = hex_val

                    if not par_is_one:
                        mask = mask[idxs_y]

                    crypto_id[mask] = f32_hash
                    crypto_cov[mask] = 1.0

                # Process Bounding Box mapping
                bbox = sam3Utils.xywhNorm2xyxy(mask_box_prob["box_xywh"], source_info["w_ori"], source_info["h_ori"])
                boxes[text_prompt][direction_name][frame_key][key] = bbox

                # Write the bounding boxes into the frame's metadata
                x1, y1, x2, y2 = bbox
                bbox_str = f"{x1};{y1};{x2};{y2}"
                metadata_boxes[frame_id][text_prompt][direction_name][f"{dir_prefix}_{text_prompt}_{key}"] = bbox_str

            if masks:
                if not bond:
                    masks_stack = np.stack(masks, axis=0)
                    mask_global = np.expand_dims(np.sum(masks_stack, axis=0), axis=-1).astype(np.float32)
                else:
                    ks = node.bondingKernelSize.value
                    bonded_bin, bonded_color = sam3Utils.bond_masks(
                        masks=masks,
                        colors=colors,
                        dilate_kernel_size=ks,
                        conflict_kernel_size=ks,
                        close_kernel_size=ks
                    )
                    mask_global = np.expand_dims(bonded_bin, axis=-1)
                    color_mask_image = bonded_color

                if is_definitive:
                    mask_images[frame_id] |= mask_global > 0

            # Save color mask image
            if node.outputColorMasks.value:
                prefix = f"colorMasks/{dir_prefix}/colorMask_{text_prompt}_{dir_prefix}_"
                output_file_color_mask = self._build_output_path(node, frame_id, prefix, color_mask_ext)
                opt_write = avimg.ImageWriteOptions()
                opt_write.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)
                image.writeImage(
                    output_file_color_mask,
                    color_mask_image,
                    source_info["h_ori"],
                    source_info["w_ori"],
                    source_info["orientation"],
                    source_info["PAR"],
                    metadata_deep_model,
                    opt_write
                )

            # Save Cryptomatte Multichannel EXR
            if output_crypto:
                prefix = f"cryptomattes/cryptomatte_{text_prompt}_{dir_prefix}_"
                cryptomatte_path = self._build_output_path(node, frame_id, prefix, ".exr")

                if not par_is_one:
                    color_mask_image = color_mask_image[idxs_y]
                
                image.writeCryptomatte(
                    cryptomatte_path,
                    crypto_name,
                    source_info["w_ori"],
                    source_info["h_ori"],
                    source_info["PAR"],
                    manifest,
                    crypto_id,
                    crypto_cov,
                    color_mask_image
                )

    def _update_tracking_at_step(
        self,
        n,
        frame_idx,
        frame_idx_to_text_prompt,
        outputs_per_frame,
        track_states,
        color_palette,
        combine_fwd_bwd
    ):
        """ Processes temporal tracking slices, resolves global IDs, and manages historical memory. """
        from segmentationRDS import sam3Utils

        # Prepare raw outputs once and keep the prepared version for the next step (same mask arrays, no copy).
        # No copy is needed below: slices are new dicts and ID assignment/merge never modify the detections.
        prepared_track = sam3Utils.prepareMasksForVisualization(outputs_per_frame[frame_idx])
        outputs_per_frame[frame_idx] = prepared_track

        # n == 0: Initialization block
        if n == 0:
            fwd_only = prepared_track
            bwd_only = prepared_track
            fwd_bwd = None

            # Properly initialize the Forward global ID tracking at n = 0
            first_frame = frame_idx
            last_frame = frame_idx_to_text_prompt[1] if len(frame_idx_to_text_prompt) > 1 else max(fwd_only.keys())
            fwd = self._slice_track(fwd_only, first_frame, last_frame)
            fwd_only, track_states["fwd"]["prev_overlap"], track_states["fwd"]["next_id"] = self._update_global_ids(
                fwd, track_states["fwd"]["prev_overlap"], track_states["fwd"]["next_id"], color_palette
            )
            logger.info(f"next_global_id_fwd = {track_states['fwd']['next_id']}")

            # Initialize backward tracking
            bwd_frame0_only = {frame_idx: bwd_only[frame_idx]}
            # Return global IDs (only the first frame is exported at this step)
            bwd_only, track_states["bwd"]["prev_overlap"], track_states["bwd"]["next_id"] = self._update_global_ids(
                bwd_frame0_only, track_states["bwd"]["prev_overlap"], track_states["bwd"]["next_id"], color_palette
            )
            logger.info(f"next_global_id_bwd = {track_states['bwd']['next_id']}")

            # Initialize merged tracking if enabled
            if combine_fwd_bwd:
                merged_frame0_only = {frame_idx: fwd_only[frame_idx]}
                fwd_bwd, track_states["merged"]["prev_overlap"], track_states["merged"]["next_id"] = self._update_global_ids(
                    merged_frame0_only, track_states["merged"]["prev_overlap"],
                    track_states["merged"]["next_id"], color_palette
                )
                logger.info(f"next_global_id_merged = {track_states['merged']['next_id']}")

            return fwd_only, bwd_only, fwd_bwd

        # n > 0: Propagation & Merging block
        track_fwd = prepared_track
        first_frame = frame_idx

        # Keep the remaining forward frames on the last segment instead of truncating to frame_idx
        if n == len(frame_idx_to_text_prompt) - 1:
            last_frame = max(track_fwd.keys())
        else:
            last_frame = frame_idx_to_text_prompt[n + 1]
        fwd = self._slice_track(track_fwd, first_frame, last_frame)

        fwd_only, track_states["fwd"]["prev_overlap"], track_states["fwd"]["next_id"] = self._update_global_ids(
            fwd, track_states["fwd"]["prev_overlap"], track_states["fwd"]["next_id"], color_palette
        )
        logger.info(f"next_global_id_fwd = {track_states['fwd']['next_id']}")

        bwd_only = None
        fwd_bwd = None

        if combine_fwd_bwd:
            track_bwd = prepared_track
            first_frame_bwd = frame_idx_to_text_prompt[n - 1]
            last_frame_bwd = frame_idx
            bwd = self._slice_track(track_bwd, first_frame_bwd, last_frame_bwd)

            bwd_only, track_states["bwd"]["prev_overlap"], track_states["bwd"]["next_id"] = self._update_global_ids(
                bwd, track_states["bwd"]["prev_overlap"], track_states["bwd"]["next_id"], color_palette
            )
            logger.info(f"next_global_id_bwd = {track_states['bwd']['next_id']}")

            # Fresh slices for merge operations (merge_tracks clears them)
            prev_prepared_track = outputs_per_frame[frame_idx_to_text_prompt[n - 1]]
            fwd_for_merge = self._slice_track(prev_prepared_track, first_frame_bwd, last_frame_bwd)
            bwd_for_merge = self._slice_track(prepared_track, first_frame_bwd, last_frame_bwd)

            merged_state = track_states["merged"]
            fwd_bwd, merged_state["prev_overlap"], merged_state["next_id"], merged_state["lost"] = \
                sam3Utils.merge_tracks(
                    fwd_results=fwd_for_merge,
                    bwd_results=bwd_for_merge,
                    prev_overlap_detections=merged_state["prev_overlap"],
                    next_global_id=merged_state["next_id"],
                    similarity_threshold_merge=0.3,
                    similarity_threshold_track=0.4,
                    use_mask=True,
                    prev_lost_detections=merged_state.get("lost"),
                )
            color_palette.generate_palette(track_states["merged"]["next_id"] + 1)
            logger.info(f"next_global_id_merged = {track_states['merged']['next_id']}")

        # Clear historical frames from memory
        del outputs_per_frame[frame_idx_to_text_prompt[n - 1]]

        return fwd_only, bwd_only, fwd_bwd

    def _track_prompt(self, node, video_predictor, session_id, order, text_prompt,
                      color_palette, source_info, tracking_state, metadata_deep_model,
                      seed=None, skip_ref_frame=False):
        """ Runs text prompting and propagation for one prompt on the sub-sequence `order`
        (list of self.image_paths indexes, local index 0 being the reference frame).

        seed: result of a previous call on the other side of the reference frame. Its detections on the
              reference frame are used as overlap detections so that global IDs stay continuous.
        skip_ref_frame: do not export the reference frame (already exported by the seeding pass).
        Returns the seed for a next pass: detections exported on the reference frame and ID counters. """
        from segmentationRDS import sam3Utils

        state_to_dir = {"fwd": "forward", "bwd": "backward", "merged": "merged"}
        anchors = {}

        def export(direction_name, frame_range, direction_results):
            if skip_ref_frame:
                frame_range = [i for i in frame_range if i != 0]
            elif 0 in frame_range:
                anchors[direction_name] = direction_results.get(0, {})
            self._export_direction_masks(
                node=node,
                order=order,
                frame_range=frame_range,
                direction_name=direction_name,
                direction_results=direction_results,
                text_prompt=text_prompt,
                color_palette=color_palette,
                source_info=source_info,
                state=tracking_state,
                metadata_deep_model=metadata_deep_model
            )

        frame_number = len(order)
        frame_idx_to_text_prompt, max_frame_num_to_track, track_dir = self._get_tracking_config(node, frame_number)
        logger.info(f"frame_idx_to_text_prompt: {frame_idx_to_text_prompt}; direction = {track_dir}")

        video_predictor.handle_request(request={"type": "reset_session", "session_id": session_id})

        outputs_per_frame = {}

        track_states = {s: {"prev_overlap": {}, "next_id": 0} for s in state_to_dir}
        if seed:
            for s, d in state_to_dir.items():
                anchor = seed["anchors"].get(d, {})
                track_states[s]["prev_overlap"] = anchor
                track_states[s]["next_id"] = max([seed["next_ids"][s]] + [int(k) + 1 for k in anchor])

        for n, frame_idx in enumerate(frame_idx_to_text_prompt):
            abs_frame = self.image_paths[order[frame_idx]][2]
            logger.info(f"Text prompt at relative frame {frame_idx} (absolute frame {abs_frame})")

            video_predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": frame_idx,
                    "text": text_prompt
                }
            )
            outputs_per_frame[frame_idx] = sam3Utils.propagateInVideo(video_predictor, session_id,
                                                                      frame_idx, max_frame_num_to_track,
                                                                      track_dir)

            seed_next_fwd = track_states["fwd"]["next_id"]
            fwd_only, bwd_only, fwd_bwd = self._update_tracking_at_step(
                n=n,
                frame_idx=frame_idx,
                frame_idx_to_text_prompt=frame_idx_to_text_prompt,
                outputs_per_frame=outputs_per_frame,
                track_states=track_states,
                color_palette=color_palette,
                combine_fwd_bwd=node.combineFwdAndBwdSeg.value
            )

            if seed and n == 0:
                # Junction diagnostic: compare raw detections of this pass on the reference frame with the seed
                anchor_ids = seed["anchors"].get("forward", {})
                raw_count = len(outputs_per_frame[0].get(0, {}))
                new_ids = sorted(k for k in fwd_only.get(0, {}) if k >= seed_next_fwd)
                matched = raw_count - len(new_ids)
                logger.info(f"Reference frame junction: {matched} object(s) matched with the previous pass "
                            f"({len(anchor_ids)} in previous pass)")
                if new_ids or matched < len(anchor_ids):
                    logger.warning(f"Reference frame junction: new IDs {new_ids}, "
                                   f"{len(anchor_ids) - matched} object(s) of the previous pass not matched")

            # write Fwd from frame_idx to frame_idx_to_text_prompt[n + 1]
            last_frame_idx_fwd = frame_number
            if n < len(frame_idx_to_text_prompt) - 1:
                last_frame_idx_fwd = frame_idx_to_text_prompt[n + 1]
            logger.debug(f"Exporting forward boxes from frame index {frame_idx} to {last_frame_idx_fwd - 1}")

            export("forward", range(frame_idx, last_frame_idx_fwd), fwd_only)

            if node.combineFwdAndBwdSeg.value:
                # write Bwd from frame_idx_to_text_prompt[n - 1] to frame_idx
                first_frame_idx_bwd = frame_idx_to_text_prompt[n - 1] + 1 if n > 0 else frame_idx
                export("backward", range(first_frame_idx_bwd, frame_idx + 1), bwd_only)

                if n > 0:
                    export("merged", range(first_frame_idx_bwd - 1, frame_idx + 1), fwd_bwd)

        return {"anchors": anchors, "next_ids": {s: track_states[s]["next_id"] for s in state_to_dir}}

    def resolve_paths(self, node):
        """ Constructs system template paths mapping to the node output parameters. """
        if node.prompt.value == "":
            raise ValueError("Text prompt is empty.")

        input_path = node.input.value
        image_paths = get_image_paths_list(input_path)
        if len(image_paths) == 0:
            raise FileNotFoundError(f"No image files found in {input_path}.")
        self.image_paths = image_paths

        # Parse and sanitize multi-line prompt lists
        self.text_prompts = re.split(r'[\n]+', node.prompt.value)
        self.text_prompts = [str(text_prompt) for text_prompt in self.text_prompts if text_prompt]

        src_filename = "<FILESTEM>" if node.keepFilename.value else "<VIEW_ID>"

        color_mask_prefix = node.output.value + "/colorMasks"
        color_mask_fwd_prefix = color_mask_prefix + "/fwd/colorMask_" + self.text_prompts[0]
        color_mask_bwd_prefix = color_mask_prefix + "/bwd/colorMask_" + self.text_prompts[0]
        color_mask_merged_prefix = color_mask_prefix + "/merged/colorMask_" + self.text_prompts[0]
        cryptomatte_prefix = node.output.value + "/cryptomattes/cryptomatte_" + self.text_prompts[0]

        node.colorMasksFwd.value = color_mask_fwd_prefix + "_fwd_" + src_filename + (".exr" if not node.combineFwdAndBwdSeg.value else ".png")
        node.colorMasksBwd.value = color_mask_bwd_prefix + "_bwd_" + src_filename + ".png"
        node.colorMasksMerged.value = color_mask_merged_prefix + "_merged_" + src_filename + ".exr"
        node.cryptomatte.value = cryptomatte_prefix + ("_merged_" if node.combineFwdAndBwdSeg.value else "_fwd_") + src_filename + ".exr"

    def processChunk(self, chunk):
        from segmentationRDS import image, sam3Utils
        from sam3.model_builder import build_sam3_video_predictor
        import torch
        from pyalicevision import image as avimg
        import json

        try:
            self.resolve_paths(chunk.node)

            logger.setLevel(chunk.node.verboseLevel.value.upper())

            if not chunk.node.input:
                logger.warning("Nothing to segment")
                return
            if not chunk.node.output.value:
                return

            logger.info(f"Chunk range from {chunk.range.start} to {chunk.range.last}")

            if not os.path.exists(chunk.node.output.value):
                os.mkdir(chunk.node.output.value)
            if chunk.node.outputCryptomatte.value and not os.path.exists(chunk.node.cryptomatteFolder.value):
                os.mkdir(chunk.node.cryptomatteFolder.value)
            if chunk.node.outputColorMasks.value and not os.path.exists(chunk.node.output.value + "/colorMasks"):
                os.mkdir(chunk.node.output.value + "/colorMasks")
            if chunk.node.outputColorMasks.value and not os.path.exists(chunk.node.colorMasksFwdFolder.value):
                os.mkdir(chunk.node.colorMasksFwdFolder.value)
            if chunk.node.outputColorMasks.value and chunk.node.combineFwdAndBwdSeg.value and not os.path.exists(chunk.node.colorMasksBwdFolder.value):
                os.mkdir(chunk.node.colorMasksBwdFolder.value)
            if chunk.node.outputColorMasks.value and chunk.node.combineFwdAndBwdSeg.value and not os.path.exists(chunk.node.colorMasksMergedFolder.value):
                os.mkdir(chunk.node.colorMasksMergedFolder.value)

            gpus_to_use = [torch.cuda.current_device()]
            video_predictor = build_sam3_video_predictor(checkpoint_path=chunk.node.segmentationModelPath.evalValue,
                                                         gpus_to_use=gpus_to_use)
            video_predictor.model.hotstart_unmatch_thresh = SAM3_HOTSTART_UNMATCH_THRESH
            logger.info(f"SAM3 hotstart_unmatch_thresh = {SAM3_HOTSTART_UNMATCH_THRESH}")
            _sam3_reset_hotstart_counters_on_reverse(video_predictor.model)

            metadata_deep_model = {}
            metadata_deep_model["Meshroom:mrSegmentation:DeepModelName"] = "SegmentAnything"
            metadata_deep_model["Meshroom:mrSegmentation:DeepModelVersion"] = "sam3-Video-TextPrompt"

            color_palette = image.paletteGenerator()
            frame_number = len(self.image_paths)

            # Convert reference frame number to an index in the sorted sequence
            ref = chunk.node.referenceFrame.value
            ref_idx = next((i for i, p in enumerate(self.image_paths) if int(p[2]) >= ref), None)
            if ref_idx is None:
                raise ValueError(f"Reference frame {ref} is after the last frame ({self.image_paths[-1][2]}).")
            logger.info(f"Reference frame {self.image_paths[ref_idx][2]} (index {ref_idx})")

            # Each pass runs the standard tracking on a sub-sequence starting at the reference frame:
            # forward to the last frame, then (if needed) reversed down to the first frame.
            orders = [list(range(ref_idx, frame_number))]
            if ref_idx > 0:
                orders.append(list(range(ref_idx, -1, -1)))

            _sam3_accept_frame_tensor()
            frames, mask_images, source_info = self._load_source_images(video_predictor.model)

            boxes = {}
            metadata_boxes = {frame_id: {} for frame_id in range(frame_number)}
            for text_prompt in self.text_prompts:
                boxes[text_prompt] = {"forward": {}, "backward": {}, "merged": {}}
                for frame_id in range(frame_number):
                    metadata_boxes[frame_id][text_prompt] = {"forward": {}, "backward": {}, "merged": {}}

            tracking_state = {
                "mask_images": mask_images,
                "boxes": boxes,
                "metadata_boxes": metadata_boxes
            }

            seeds = {}
            for pass_idx, order in enumerate(orders):
                logger.info(f"Tracking pass from frame {self.image_paths[order[0]][2]} to frame {self.image_paths[order[-1]][2]}")
                response = video_predictor.handle_request(
                    request={"type": "start_session", "resource_path": [(frames[order], source_info["shape"][0], source_info["shape"][1])]}
                )
                session_id = response["session_id"]
                if pass_idx == len(orders) - 1:
                    # SAM3 keeps its own copy of the frames (on the GPU)
                    del frames

                # Run temporal tracking queries per text prompt configuration
                for text_prompt in self.text_prompts:
                    logger.info(f"Processing prompt: {text_prompt}")
                    metadata_deep_model["Meshroom:mrSegmentation:Prompt"] = text_prompt
                    # Second pass is seeded with the reference frame results of the first one for ID continuity
                    seed = self._track_prompt(chunk.node, video_predictor, session_id, order, text_prompt,
                                              color_palette, source_info, tracking_state, metadata_deep_model,
                                              seed=seeds.get(text_prompt), skip_ref_frame=pass_idx > 0)
                    if pass_idx == 0:
                        seeds[text_prompt] = seed

                video_predictor.handle_request(request={"type": "close_session", "session_id": session_id})

            prompts = [text_prompt.strip() for text_prompt in self.text_prompts if text_prompt.strip()]
            metadata_deep_model["Meshroom:mrSegmentation:Prompt"] = ";".join(prompts)

            logger.info("Writing definitive binary masks to disk...")
            for frame_id in range(frame_number):
                if chunk.node.maskInvert.value:
                    mask = (mask_images[frame_id][:, :, 0:1] == 0).astype('float32')
                else:
                    mask = (mask_images[frame_id][:, :, 0:1] > 0).astype('float32')
                logger.info(f"frame_id: {frame_id} - {self.image_paths[frame_id][0]}")

                output_file_mask = self._build_output_path(chunk.node, frame_id, "", "." + chunk.node.extensionOut.value)
                opt_write = avimg.ImageWriteOptions()
                opt_write.toColorSpace(avimg.EImageColorSpace_NO_CONVERSION)

                if Path(output_file_mask).suffix.lower() == ".exr":
                    opt_write.exrCompressionMethod(avimg.EImageExrCompression_stringToEnum("DWAA"))
                    opt_write.exrCompressionLevel(300)

                frame_metadata_deep_model = dict(metadata_deep_model)
                for prompt in self.text_prompts:
                    for direction in ["forward", "backward", "merged"]:
                        for k, box in metadata_boxes[frame_id][prompt][direction].items():
                            frame_metadata_deep_model["Meshroom:mrSegmentation:" + k] = box

                image.writeImage(output_file_mask, mask, source_info["h_ori"],
                                 source_info["w_ori"], source_info["orientation"],
                                 source_info["PAR"], frame_metadata_deep_model, opt_write)

            json_filename = chunk.node.bboxesFile.value
            logger.info(f"Writing bounding boxes metadata to {json_filename}")
            with open(json_filename, "w", encoding="utf_8") as file:
                json.dump(boxes, file, indent=4, ensure_ascii=False)

        finally:
            torch.cuda.empty_cache()


def get_image_paths_list(input_path):
    from pyalicevision import sfmData
    from pyalicevision import sfmDataIO

    image_paths = []

    from segmentationRDS.sfmData import isSfmDataFile
    if isSfmDataFile(input_path):
        if Path(input_path).exists():
            data = sfmData.SfMData()
            if sfmDataIO.load(data, input_path, sfmDataIO.ALL):
                views = data.getViews()
                for view_id, view in views.items():
                    image_paths.append((Path(view.getImage().getImagePath()), str(view_id), view.getFrameId()))

            # Temporal order (frame_2 before frame_10), path order for equal frame IDs
            image_paths.sort(key=lambda x: (x[2], x[0]))
    else:
        raise ValueError(f"Input path '{input_path}' is not a valid path (folder or sfmData file).")
    return image_paths
