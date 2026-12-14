# Docker (hardware-free stages only)

Passing USB into a container is unreliable on macOS and Windows, so the
benchmark itself always runs natively. The container is for the stages that only
need CPU and a C compiler:

```bash
docker build -f docker/Dockerfile -t tinylm .
docker run --rm tinylm pytest -q            # dataset, quant, integer reference, golden host
docker run --rm tinylm python scripts/gen_dataset.py --language en
docker run --rm tinylm python scripts/export_c.py --model config/models/lm-r4-8b-d48-l2.yaml
```

Training needs the `[train]` extra, which is not installed in this image on
purpose (it would double the image size for a step that usually runs on the
author's machine or Colab):

```bash
docker run --rm -it tinylm pip install torch --index-url https://download.pytorch.org/whl/cpu
```
