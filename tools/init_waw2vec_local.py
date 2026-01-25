import os
from huggingface_hub import snapshot_download

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/wav2vec2_emotion"))
os.makedirs(base_dir, exist_ok=True)

snapshot_download(
    repo_id="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
    local_dir=base_dir,
    local_dir_use_symlinks=False
)
