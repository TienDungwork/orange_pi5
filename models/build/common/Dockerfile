FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CIX_SDK_ROOT=/opt/cix-sdk \
    CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget git build-essential cmake ninja-build pkg-config \
    python3 python3-dev python3-pip python3-venv \
    libglib2.0-0 libgl1 libgomp1 libstdc++6 libsndfile1 libtinfo5 \
    && rm -rf /var/lib/apt/lists/*

# Reproducible x86_64 Python environment. The proprietary CIX/NOE SDK is
# is embedded below so the exported image is self-contained.
RUN python3 -m venv /opt/cix-venv && \
    /opt/cix-venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel && \
    /opt/cix-venv/bin/pip install --no-cache-dir \
      numpy==1.26.4 onnx==1.17.0 onnxruntime==1.20.1 \
      opencv-python-headless==4.10.0.84 pyyaml==6.0.2
ENV PATH=/opt/cix-venv/bin:$PATH
ENV LD_LIBRARY_PATH=/opt/cix-venv/lib/python3.10/site-packages/AIPUBuilder/simulator-lib:/opt/cix-venv/lib/python3.10/site-packages/AIPUBuilder/simulator-lib:$LD_LIBRARY_PATH

COPY cix_noe_sdk_25_q3_release/ /opt/cix-sdk/
RUN /opt/cix-venv/bin/pip install --no-cache-dir --no-deps \
      /opt/cix-sdk/CixBuilder-6.1.3407.2-cp310-none-linux_x86_64.whl && \
    /opt/cix-venv/bin/python -m pip install --no-cache-dir \
      absl-py==2.2.2 astunparse==1.6.3 attrs==25.3.0 cloudpickle==3.1.1 \
      decorator==5.2.1 editdistance==0.8.1 flatbuffers==25.2.10 \
      h5py==3.13.0 jinja2==3.1.6 markdown==3.8 ml-dtypes==0.2.0 \
      networkx==3.4.2 onnxoptimizer==0.3.13 onnxsim==0.4.36 \
      opt-einsum==3.4.0 pillow==11.2.1 psutil==7.0.0 pyfma==0.1.6 \
      pygments==2.19.1 pyparsing==3.2.3 python-dateutil==2.9.0.post0 \
      requests==2.32.3 scipy==1.15.3 six==1.17.0 synr==0.6.0 \
      tensorboard==2.14.0 tensorflow-estimator==2.14.0 termcolor==3.1.0 \
      werkzeug==3.1.3 rich==14.0.0 && \
    /opt/cix-venv/bin/pip install --no-cache-dir tqdm==4.67.1 && \
    /opt/cix-venv/bin/pip install --no-cache-dir \
      torch==2.7.0+cpu torchvision==0.22.0+cpu \
      --index-url https://download.pytorch.org/whl/cpu && \
    /opt/cix-venv/bin/pip install --no-cache-dir tensorflow-cpu==2.14.0

COPY scripts/ /opt/cix-image/scripts/
RUN chmod +x /opt/cix-image/scripts/*.sh
WORKDIR /workspace
ENTRYPOINT ["/opt/cix-image/scripts/entrypoint.sh"]
