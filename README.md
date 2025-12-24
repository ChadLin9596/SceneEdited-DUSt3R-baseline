# SceneEdited-DUSt3R-baseline

### Installation

```bash
module load cuda/12.8
cd src/scene_edited_dust3r/dust3r/croco/models/curope
python setup.py build_ext --inplace
pip install roma

cd src/scene_edited_dust3r
wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth

cd SceneEdited-DUSt3R-baseline
pip install -e .
```
