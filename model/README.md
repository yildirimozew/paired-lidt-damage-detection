# Model checkpoint

The final EMA checkpoint is distributed from the Hugging Face model repository:

[yildirimozew2/lidt-convnext-base](https://huggingface.co/yildirimozew2/lidt-convnext-base)

It is not stored in Git because the file is approximately 350 MB.

Locked model settings are in `configs/final_model.json`. The SHA-256 digest is recorded in `checksums.txt`.

The checkpoint contains model weights and training provenance only. It does not contain source images.

```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    repo_id="yildirimozew2/lidt-convnext-base",
    filename="convnext_base_ema.pt",
)
```


