<div align="center">
    <h1>SynHMR: Synergistic Joint-Mesh Modeling for LiDAR-based Human Mesh Reconstruction (ECCV 2026)</h1>
    <div>
        <a href="https://github.com/ShiRui1208/" target="_blank">Rui Shi</a><sup>1</sup>&emsp;
        <a href="https://github.com/AnxQ/" target="_blank">Xiaoqi An</a><sup>1</sup>&emsp;
        <a href="https://sharling-lz.github.io/" target="_blank">Lin Zhao</a><sup>1</sup>&emsp;
        <a href="https://scholar.google.com/citations?user=N1Y-n5EAAAAJ&hl=en" target="_blank">Di Wang</a><sup>2</sup>&emsp;
        <a href="https://gcatnjust.github.io/ChenGong/index.html" target="_blank">Chen Gong</a><sup>3</sup>&emsp;
        <a href="https://scholar.google.com.sg/citations?user=61LOyWUAAAAJ&hl=en" target="_blank">Le Zhang</a><sup>4</sup>
    </div>
    <div>
        <sup>1</sup>School of Computer Science and Engineering, Nanjing University of Science and Technology
    </div>
    <div>
        <sup>2</sup>School of Computer Science and Technology, Xidian University
    </div>
    <div>
        <sup>3</sup>School of Automation and Intelligent Sensing, Shanghai Jiao Tong University
    </div>
    <div>
        <sup>4</sup>School of Information and Communication Engineering, University of Electronic Science and Technology of China
    </div>
    <div>
        <a href="https://arxiv.org/abs/2612.20893" target="_blank"><img src="https://img.shields.io/badge/arXiv-PDF-b31b1b.svg" alt="arXiv PDF"></a>
        <a href="https://www.apache.org/licenses/LICENSE-2.0" target="_blank"><img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey.svg" alt="License Apache-2.0"></a>
    </div>
</div>

<br>

<p align="justify">
We propose SynHMR, a single-frame LiDAR-based human mesh reconstruction framework for robust human understanding from sparse point clouds. Existing methods usually follow a decoupled pipeline that first estimates skeletal joints and then reconstructs the mesh, which may propagate pose errors under sparse and incomplete LiDAR observations. To address this issue, SynHMR performs synergistic joint-mesh modeling by representing both skeletal joints and sampled mesh vertices as queries. A Geometry-Aware Transformer enables bidirectional interaction between joint and vertex queries, where skeletal guidance helps mesh reconstruction and surface constraints help correct joint estimation. We further introduce a Noise-Augmented Learning strategy to improve robustness during training. Extensive experiments on LiDARHuman26M, SLOPER4D, and Human-M3 demonstrate that SynHMR achieves state-of-the-art performance among LiDAR-based human mesh reconstruction methods.
</p>



## SynHMR Framework
![Paper](assets/framework.png)


## Environment
### 1. Clone the project
```bash
git clone --recursive https://github.com/ShiRui1208/SynHMR.git
cd SynHMR
```

### 2. Create environment
```text
conda create -n synhmr python=3.7 -y
conda activate synhmr
pip install torch==1.8.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
pip install numpy==1.21.6
pip install scipy==1.7.3
pip install h5py==3.8.0
pip install tqdm==4.67.1
pip install opencv-python==4.12.0.88
pip install yacs==0.1.8
pip install plyfile==0.9
pip install PyYAML==6.0.1
pip install chumpy==0.70
pip install wandb==0.18.7
```

### 3. Configure Wandb for logging (Optional)
```bash
pip install wandb
wandb login
```


## Datas and Checkpoints
We provide the preprocessed training and test sets in HDF5 format, along with the corresponding model checkpoints for LiDARHuman26M, SLOPER4D, and Human-M3.
Download the `hdf5_file` and `checkpoints` folders from [Google Drive](https://drive.google.com/drive/folders/1BlaPk3h66cCNLbKtn5DTUJw4hL2Ir228?usp=sharing) and place them in the root directory of SynHMR.


## Train
```text
python train.py --threads 8 --gpu 0 --dataset lidarh26m
```


## Test
```text
python train.py --threads 8 --gpu 0 --dataset lidarh26m --ckpt_path output/<run_name>/model/best-train-loss.pth --eval --eval_bs 4
```


## Acknowledgements
We thank the following open source projects for helping us implement our idea.
- [Pointcept](https://github.com/Pointcept/Pointcept)
- [LiDARCap](https://github.com/jingyi-zhang/LiDARCap)
- [LiDAR-HMR](https://github.com/soullessrobot/LiDAR-HMR)
- [MvP](https://github.com/sail-sg/mvp)
- [Poseur](https://github.com/aim-uofa/Poseur)


## Citation
```bibtex
@inproceedings{shi2026synhmr,
  title={{SynHMR}: Synergistic Joint-Mesh Modeling for {LiDAR}-based Human Mesh Reconstruction},
  author={Shi, Rui and An, Xiaoqi and Zhao, Lin and Wang, Di and Gong, Chen and Zhang, Le},
  booktitle={European Conference on Computer Vision},
  pages={378--395},
  year={2026},
  publisher={Springer}
}
```
