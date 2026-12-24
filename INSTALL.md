# Installation

## With the Meshroom plugin manager

mrSegmentation can be installed from the Meshroom plugin manager (meshroomHub registry), from the UI or with:
```
meshroom_plugins install mrSegmentation
```

The plugin manager creates the plugin's virtual environment from `pyproject.toml` (PyTorch 2.11 with CUDA 12.8, required for NVIDIA RTX 50-series GPUs) and
downloads the RAM++, Grounding DINO, SAM and SAM 3 models (about 9.9 GB) into its `models` folder.
See [SAM 3 model](#sam-3-model) for the SAM 3 checkpoint and its license.

On Windows, use 64-bit CPython 3.10–3.12 and install the
[Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe).
The plugin manager installs `triton-windows` 3.6, which provides the `triton` module for SAM 3
and matches PyTorch 2.11.

See [Hardware](README.md#hardware) for the supported GPUs.

### Older NVIDIA GPUs

The CUDA 12.8 build of PyTorch 2.11 does not support Maxwell, Pascal and Volta GPUs
(GeForce GTX 9xx/10xx, Quadro M/P, Titan V, Tesla V100), and does not fall back to the CPU on them.
For these GPUs, install the CUDA 12.6 build of the same PyTorch version in the plugin's virtual environment
(NVIDIA driver 560 or newer), with `pip` or `uv pip`:
```
pip install torch==2.11.0+cu126 torchvision==0.26.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```
For a manual installation, replace `cu128` with `cu126` in `torch-requirements.txt`.
The CUDA 12.6 build does not support RTX 50-series GPUs.

## Manual installation

For the installation, a version of Python >= 3.9 is required.

### Dependencies

It is recommended to install the dependencies of mrSegmentation through a virtual environment. 

> [!TIP]
> Meshroom expects the virtual environment to be named "venv", otherwise it will not be recognised.

> [!NOTE]  
> By default, some of the dependencies in the `requirements.txt` file install a CPU-only version of PyTorch. The plugin will run smoothly on the CPU, but for better performances, it is advised to install the GPU-enabled version of PyTorch.
> The optional `torch-requirements.txt` file installs PyTorch with CUDA 12.8 support, which is required for NVIDIA RTX 50-series GPUs.

- On Linux:
```
cd /path/to/mrSegmentation
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# For GPU support (optional)
pip install -r torch-requirements.txt --upgrade --force-reinstall

deactivate
```

- On Windows:
```
cd /path/to/mrSegmentation
python -m venv venv
.\venv\Scripts\activate.bat
pip install -r requirements.txt

# For GPU support (optional)
pip install -r torch-requirements.txt --upgrade --force-reinstall

deactivate
```

### Models

#### Downloading models

Models are available on the [following repository](https://gitlab.com/alicevision/imagepromptnnmodels).
```
git clone -n --depth=1 --filter=tree:0 https://gitlab.com/alicevision/imagepromptnnmodels
cd imagepromptnnmodels
git sparse-checkout set --no-cone /models
git checkout
```

It is recommended to move the `models` folder to the mrSegmentation repository, at the top-level.

#### Setting up environment variables

The following environment variables need to be set for the nodes to find the appropriate models and use the correct settings:

```
TRANSFORMERS_OFFLINE=TRUE
RDS_DETECTION_MODEL_PATH=/path/to/models/groundingdino_swint_ogc.pth
RDS_RECOGNITION_MODEL_PATH=/path/to/models/ram_plus_swin_large_14m.pth
RDS_SEGMENTATION_MODEL_PATH=/path/to/models/sam_vit_h_4b8939.pth
RDS_TOKENIZER_PATH=/path/to/models/tokenizer
```

### Setting up mrSegmentation for Meshroom

- On Linux:
```
export MESHROOM_PLUGINS_PATH=/path/to/mrSegmentation:$MESHROOM_PLUGINS_PATH
```

- On Windows:
```
set MESHROOM_PLUGINS_PATH=/path/to/mrSegmentation;%MESHROOM_PLUGINS_PATH%
```

## SAM 3 model

The SAM 3 nodes (`ImageSegmentationSam3`, `VideoSegmentationSam3*`) use `sam3.pt` of
[facebook/sam3](https://huggingface.co/facebook/sam3) (gated), under the
[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE): use restrictions in its section 1.b,
acknowledgement required in publications.

The plugin manager downloads it with its license into `models/sam3/`, from the ungated, byte-identical
[ModelScope mirror](https://modelscope.cn/models/facebook/sam3). For a manual installation:
```
wget -P /path/to/sam3 https://modelscope.cn/models/facebook/sam3/resolve/96f3e1b404ba14f2cfac60ee6ae87c269a7b7923/sam3.pt
sha256sum /path/to/sam3/sam3.pt  # 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
export RDS_SAM3_MODEL_PATH=/path/to/sam3/sam3.pt
```

For a manual SAM 3 installation, use CPython 3.10–3.12 and install the Python packages in the virtual environment:
```
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git@7f473cfd983d5eb43040ff608f66bff0d7bdcb53" "setuptools<81" psutil
pip install "triton-windows==3.6.*; sys_platform == 'win32'"  # on Linux, PyTorch installs triton
```
