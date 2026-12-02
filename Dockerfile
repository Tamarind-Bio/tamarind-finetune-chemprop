# Chemprop finetuning on Tamarind: trains with the stock `chemprop train` CLI (v2.2.3) and serves the models it
# trained. Public base image only. Everything the run needs is baked here: the runtime has no network.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# libxrender1: RDKit's drawing code links it (the built-in image installed it for the same reason).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# The SDK from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter), then chemprop
# at the version the built-in tool ships (tamarind-tools-chemprop: chemprop/__init__.py says 2.2.3).
# tensorboard is deliberately NOT installed: chemprop falls back to Lightning's CSVLogger, whose metrics.csv this
# tool follows live (the built-in image behaves the same way).
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    chemprop==2.2.3

# CheMeleon foundation weights (used when useFoundation is on). chemprop reads $HOME/.chemprop/chemeleon_mp.pt and
# downloads it from Zenodo when missing, which the runtime cannot do; train.py points HOME at this directory for the
# chemprop subprocess only. Source: Zenodo record 15460715 (MIT), 34,859,448 bytes, md5 from the Zenodo record API.
ENV CHEMPROP_HOME_DIR=/opt/chemprop-home
RUN mkdir -p /opt/chemprop-home/.chemprop \
    && python -c "import hashlib, urllib.request; \
p='/opt/chemprop-home/.chemprop/chemeleon_mp.pt'; \
urllib.request.urlretrieve('https://zenodo.org/records/15460715/files/chemeleon_mp.pt', p); \
h=hashlib.md5(open(p,'rb').read()).hexdigest(); \
assert h=='6a80b54fdb7de37ef0374d302f01e8ce', h" \
    && chmod -R a+rwX /opt/chemprop-home

WORKDIR /app
COPY . /app
