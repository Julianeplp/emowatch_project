from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="../audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
    local_dir="../models/wav2vec2_emotion",
    local_dir_use_symlinks=False
)
