source /root/miniconda3/etc/profile.d/conda.sh
conda activate wm_safety

export http_proxy=http://127.0.0.1:17897
export https_proxy=http://127.0.0.1:17897
export HTTP_PROXY=http://127.0.0.1:17897
export HTTPS_PROXY=http://127.0.0.1:17897

export WM_HOME=/root/autodl-tmp/yuetao/world_model_safety
export MODELS_DIR=/root/autodl-tmp/models
export DATASETS_DIR=/root/autodl-tmp/datasets

echo "World Model Safety environment activated."
echo "Project: $WM_HOME"
echo "Models: $MODELS_DIR"
echo "Datasets: $DATASETS_DIR"
