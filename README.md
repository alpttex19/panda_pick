环境配置

```bash
conda create -n panda_pick python=3.10 -y
conda activate panda_pick
pip install -e .
pip install rscope
# 运行以下命令检查 JAX 是否正确安装并使用 GPU（如果可用）：
python -c "import jax; print(jax.default_backend())"
# 如果显示 'gpu'，则 JAX 已正确安装并正在使用 GPU。否则运行：
pip install -U "jax[cuda12]" --index-url https://pypi.org/simple
```


训练PPO算法：

```bash
conda activate panda_pick
python train_jax_ppo.py --env_name PandaPickSphere --rscope_envs 16 --run_evals=False --deterministic_rscope=True

# 在另一个终端
conda activate panda_pick
python -m rscope
```


```bash
# 实时窗口（需要有 DISPLAY 环境，如桌面或 VNC）
python inference.py \
    --checkpoint_path logs/<exp>/checkpoints \
    --env_name PandaPickSphere \
    --realtime

# 保存视频（无头服务器也可用，走 EGL）
python inference.py \
    --checkpoint_path logs/<exp>/checkpoints \
    --env_name PandaPickSphere \
    --output inference.mp4
```