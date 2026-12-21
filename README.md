# RailCalibNet

## lidar_pro 的作用

`lidar_pro` 使用相机内参将 LiDAR 点云投影成单通道深度图。训练和测试时

## 安装 lidar_pro


```bash
LIDAR_PRO_CUDA=1 python -m pip install -e ./lidar_pro_package --no-build-isolation --no-deps
python -c "from lidar_pro_package import lidar_pro; print(lidar_pro.HAS_CUDA_EXTENSION)"
```

输出 `True` 表示扩展加载成功。没有 CUDA 编译环境时可跳过扩展安装，程序会自动使用 PyTorch 投影。
