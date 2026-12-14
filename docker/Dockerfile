# Hardware-free stages only: dataset, training, quantization, export, golden host
# test, compile-only builds. Benchmarks on real boards always run natively.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/tinylm
COPY requirements.txt requirements.lock pyproject.toml README.md LICENSE ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock \
    || pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY config ./config
COPY data ./data
COPY firmware ./firmware
COPY bench ./bench
COPY artifacts ./artifacts

RUN pip install --no-cache-dir -e . --no-deps

# Everything that does not need a board:
CMD ["pytest", "-q"]
