# mrSegmentation

A plugin for Meshroom that provides nodes and templates to perform segmentation-related tasks.

The implementation of this plugin relies on the following models:
- [Recognize Anything Plus Model (RAM++)](https://github.com/xinyu1205/recognize-anything?tab=readme-ov-file#toolbox-checkpoints)
- [Grouding DINO](https://github.com/IDEA-Research/GroundingDINO?tab=readme-ov-file#hammer_and_wrench-install)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything?tab=readme-ov-file#segment-anything)

A repository containing these models can be found [here](https://gitlab.com/alicevision/imagepromptnnmodels).

## Hardware

- **GPU:** an NVIDIA GPU of the Turing generation (GeForce RTX 20 / GTX 16, Quadro RTX) or newer, up to the
  RTX 50-series (Blackwell). The plugin installs PyTorch 2.11 built with CUDA 12.8, which no longer supports
  older GPUs (Maxwell, Pascal and Volta: GeForce GTX 9xx/10xx, Quadro M/P, Titan V, Tesla V100).
  On these GPUs the nodes fail with "no kernel image is available for execution on the device";
  see [INSTALL.md](INSTALL.md#older-nvidia-gpus) for a workaround.
- **Driver:** NVIDIA driver 570 or newer (required by CUDA 12.8).
- **Disk:** about 9.9 GB for the models.
