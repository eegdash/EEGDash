FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libopenblas-dev \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# eegdash pulls braindecode, torch, MNE, MNE-BIDS, scikit-learn and matplotlib;
# the HPC tutorial's EEGPrep preprocessors also need eegprep.
RUN pip install --upgrade pip && \
    pip install eegdash 'eegprep[eeglabio]>=0.2.23,<0.3'

WORKDIR /workspace
CMD ["python", "--version"]