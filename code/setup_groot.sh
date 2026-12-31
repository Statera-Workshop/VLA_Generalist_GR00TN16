#!/usr/bin/env bash
# setup_groot.sh - CPU only: environment p4_groot (copy of p4_llava + packages of the GR00T repositories), the three releases at fixed commits, the demo
# episodes of N1.6 (Git LFS files, fetched one by one), then adds the GR00T jobs to the running light queue. Nothing existing is changed or deleted.
set -u
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
E=<data_root>/envs; PY=$E/p4_groot/bin/python; export PIP_CACHE_DIR=<data_root>/cache/pip NO_ALBUMENTATIONS_UPDATE=1
[ -x $PY ] || conda create -y -q -p $E/p4_groot --clone $E/p4_llava 2>&1 | tail -n 1
$PY -m pip freeze | grep -iE "^(torch|torchvision|transformers|numpy|tokenizers|huggingface.hub)==" > state/groot_pins.txt
$PY -m pip install -q -c state/groot_pins.txt albumentations==1.4.18 kornia dm-tree numpydantic pandas pyarrow av decord tyro pyzmq msgpack msgpack-numpy lmdb gitpython \
  diffusers==0.35.1 scipy termcolor omegaconf requests 2>&1 | tail -n 3
A=$($PY -c "import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())")
$PY -c "import flash_attn" 2>/dev/null || $PY -m pip install -q --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abi${A}-cp311-cp311-linux_x86_64.whl" 2>&1 | tail -n 2
mkdir -p ext
get() { mkdir -p "ext/$2"; [ -f "ext/$2/.git/ok_$3" ] || (cd "ext/$2" && git init -q . && GIT_LFS_SKIP_SMUDGE=1 git fetch -q --depth 1 "https://github.com/$1" "$3" && GIT_LFS_SKIP_SMUDGE=1 git checkout -q -f FETCH_HEAD -- $4 && touch ".git/ok_$3"); [ -f "ext/$2/.git/ok_$3" ] && echo "code $2 ok"; }
get NVIDIA/Isaac-GR00T gr00t_n1 755876a9afdb41ca6eb6383b36f4a0adb085c73f .
get NVIDIA/Isaac-GR00T gr00t_n15 4af2b622892f7dcb5aae5a3fb70bcb02dc217b96 .
get NVIDIA/Isaac-GR00T gr00t_n16 5dc80c4afd726b34faad1d8f7e007a13b34e4c88 .
get facebookresearch/pytorch3d pytorch3d_rot 75ebeeaea0908c5527e7b1e305fbc7681382db47 "pytorch3d/__init__.py pytorch3d/transforms pytorch3d/common"
D=demo_data/gr1.PickNPlace
for f in $(cd ext/gr00t_n16 && find $D -name "*.mp4" -o -name "*.parquet" | grep "^$D"); do
  if head -c 40 "ext/gr00t_n16/$f" | grep -q "git-lfs"; then
    curl -sfL -o "ext/gr00t_n16/$f.new" "https://media.githubusercontent.com/media/NVIDIA/Isaac-GR00T/5dc80c4afd726b34faad1d8f7e007a13b34e4c88/$f" && mv "ext/gr00t_n16/$f.new" "ext/gr00t_n16/$f"
  fi
done
n=$(find ext/gr00t_n16/$D -name "*.mp4" -size +10k | wc -l); m=$(find ext/gr00t_n16/$D -name "*.parquet" -size +10k | wc -l); echo "N1.6 demo files: $n videos, $m tables"
[ "$n" = 5 ] && [ "$m" = 5 ] || { echo "SETUP_GROOT: FAILED (demo files)"; exit 1; }
$PY -c "import torch, flash_attn, transformers, numpy; print('torch', torch.__version__, 'flash_attn', flash_attn.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__)" || { echo "SETUP_GROOT: FAILED (packages)"; exit 1; }
for v in n1 n15; do PYTHONPATH=ext/gr00t_$v:ext/pytorch3d_rot $PY -W ignore -c "import gr00t.model.policy, gr00t.data.dataset, gr00t.experiment.data_config; print('$v import ok')" 2> state/groot_err.txt || { tail -n 5 state/groot_err.txt; echo "SETUP_GROOT: FAILED ($v)"; exit 1; }; done
PYTHONPATH=ext/gr00t_n16 $PY -W ignore -c "import gr00t.model, gr00t.policy.gr00t_policy, gr00t.eval.open_loop_eval; print('n16 import ok')" 2> state/groot_err.txt || { tail -n 5 state/groot_err.txt; echo "SETUP_GROOT: FAILED (n16)"; exit 1; }
cp jobs/wait_groot.txt jobs/p4_light6_zgroot.txt
echo "SETUP_GROOT: OK, $(grep -vc '^#' jobs/p4_light6_zgroot.txt) jobs added"
