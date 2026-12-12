FROM nvcr.io/nvidia/tritonserver:23.05-py3 AS serving-develop
RUN pip install requests ms2pip==3.13 psm-utils pandas pyteomics==4.6.2 rdkit==2024.3.5
HEALTHCHECK --start-period=10m --interval=30s --retries=50 CMD curl --fail localhost:8501/v2/health/ready
CMD [ "/models/start.py" ]

FROM serving-develop AS serving-prod
COPY ./models  /models

# A directory of InstaNovo wheels, for an image of an InstaNovo that isn't on PyPI yet: pass one with
# --build-context instanovo-wheels=<directory>. Empty otherwise.
FROM scratch AS instanovo-wheels

# InstaNovo (models/InstaNovo) needs Python >= 3.11, so it gets its own image. Triton 24.12 is the first release
# on Python 3.12 and the last on CUDA 12.6.
# InstaNovo needs PyTorch 2.13 or 2.14, which PyTorch builds for two CUDA versions. TORCH_CUDA picks one:
# - cu126 (default): NVIDIA driver 525 or later, GPUs up to Hopper.
# - cu130: driver 580 or later, Turing to Blackwell (e.g. the RTX 50 series and B200).
FROM nvcr.io/nvidia/tritonserver:24.12-py3 AS serving-instanovo-develop
# The checkpoints the endpoints predict with, so a container doesn't download them at startup. InstaNovo reads them
# from INSTANOVO_CACHE_DIR, which any user can read. Fetched first, so a new InstaNovo doesn't fetch them again.
ARG INSTANOVO_RELEASE_URL=https://github.com/instadeepai/InstaNovo/releases/download/1.3.0
ENV INSTANOVO_CACHE_DIR=/opt/instanovo/checkpoints
RUN mkdir -p "${INSTANOVO_CACHE_DIR}" && cd "${INSTANOVO_CACHE_DIR}" && \
    for checkpoint in instanovo-v1.3.0-seed101 instanovo-v1.3.0-seed102 instanovo-v1.3.0-seed103 instanovoplus-v1.3.0-alpha; do \
      curl -fsSL --retry 5 -O "${INSTANOVO_RELEASE_URL}/${checkpoint}.ckpt" || exit 1; \
    done && \
    printf '%s\n' \
      "699d80f7e41885ac635b01badab1e3a875efb20e83ab233fd521bb609727ced7  instanovo-v1.3.0-seed101.ckpt" \
      "32185975a9527dfa2834acb9014c6b97a14ec538d12b82f67335781b95af6f75  instanovo-v1.3.0-seed102.ckpt" \
      "305ba7df563b6059ee9be250a91c0e6b199b650b9f89572bf9860b9847ebfb2c  instanovo-v1.3.0-seed103.ckpt" \
      "cd452428405d1b38bf36fd54595e8dc583c23795701e9afe05f1a6f676a5231f  instanovoplus-v1.3.0-alpha.ckpt" \
      | sha256sum -c - && \
    chmod -R a+rX /opt/instanovo
# What pip installs as InstaNovo: a release with the serving code (instanovo.serving.koina, 1.4.0 or later), or a
# wheel from the instanovo-wheels context, e.g. INSTANOVO=/instanovo-wheels/instanovo-1.4.0-py3-none-any.whl
ARG INSTANOVO=instanovo==1.4.0
ARG TORCH_VERSION=2.14.1
ARG TORCH_CUDA=cu126
# pip can't upgrade Ubuntu's blinker, which mlflow needs a newer one of, so it installs one next to it first.
RUN --mount=type=bind,from=instanovo-wheels,target=/instanovo-wheels \
    pip install --no-cache-dir --ignore-installed blinker && \
    pip install --no-cache-dir --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
      "torch==${TORCH_VERSION}+${TORCH_CUDA}" "${INSTANOVO}" requests && \
    python3 -c "import instanovo.serving.koina"
HEALTHCHECK --start-period=10m --interval=30s --retries=50 CMD curl --fail localhost:8501/v2/health/ready
CMD [ "/models/start.py" ]

FROM serving-instanovo-develop AS serving-instanovo-prod
COPY ./models  /models

FROM nvcr.io/nvidia/tritonserver:24.07-py3-sdk AS util
RUN add-apt-repository ppa:git-core/ppa
RUN apt-get update
RUN apt-get install -y git vim curl ripgrep zlib1g zlib1g-dev libssl-dev libbz2-dev libsqlite3-dev libncursesw5 libffi-dev libreadline-dev locales pipx
RUN locale-gen en_US.UTF-8
RUN pip install pip jinja2 packaging
# Setup user
ARG UID=1000
ARG GID=1000
RUN groupadd -f -g $GID devuser
RUN useradd -l -ms /bin/bash devuser -u $UID -g $GID --non-unique
# Setup pyenv
RUN git clone https://github.com/pyenv/pyenv.git /home/devuser/.pyenv
RUN rm /home/devuser/.bashrc
RUN echo 'export PYENV_ROOT="/home/devuser/.pyenv"' >> /home/devuser/.bashrc
RUN echo 'command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"' >> /home/devuser/.bashrc
RUN echo 'eval "$(pyenv init -)"' >> /home/devuser/.bashrc
RUN chmod -R 777 /home/devuser/
RUN source /home/devuser/.bashrc && pyenv install 3.10 3.11 3.12 3.13
RUN chmod 777 /home/devuser/.pyenv/shims
# Setup node with nvm
ARG NVM_DIR="/home/devuser/.nvm"
RUN git clone https://github.com/nvm-sh/nvm.git "$NVM_DIR"
RUN cd "$NVM_DIR" && git checkout `git describe --abbrev=0 --tags --match "v[0-9]*" $(git rev-list --tags --max-count=1)`
RUN sh "$NVM_DIR/nvm.sh"
RUN chmod 777 /home/devuser/.nvm
RUN echo 'export NVM_DIR="/home/devuser/.nvm"' >> /home/devuser/.bashrc
RUN echo '[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"' >> /home/devuser/.bashrc
RUN echo '[ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"' >> /home/devuser/.bashrc
RUN source /home/devuser/.bashrc && nvm install 20
# Setup CI scripts
COPY ./koina_*.sh /usr/local/bin/
HEALTHCHECK --start-period=3m --interval=4m --retries=40 CMD [ "ls", "/tmp/done_setup" ]
# Install pipx dependencies
ARG PIPX_HOME=/home/devuser/.local/pipx/venvs
ARG PIPX_BIN_DIR=/home/devuser/.local/bin
RUN pipx install poetry
RUN pipx install nox
RUN pipx inject nox nox-poetry
RUN chmod -R 777 /home/devuser/.local
