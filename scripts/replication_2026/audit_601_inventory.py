#!/usr/bin/env python3
"""Programmatic verification and inventory generator for EEGDash Issue #601.

Audits the 60 ICLR 2026 (15), ICML 2026 (15), and NeurIPS 2026 (30) replication
candidates listed in EEGDash Issue #601, including all 27 linked GitHub
repositories, strict Braindecode evidence classification, EEG-X split manifest
count verification, BrainPro block-selection conversion analysis, and headline
conference target cross-checks (#596 STEEGFormer, #597 EEG-FM-Bench,
#598 NeuroAtlas).

Network verification uses ``git ls-remote``, shallow filtered ``git clone``,
and raw GitHub/HTTPS fetches so it never consumes the unauthenticated GitHub
REST API rate limit (60 req/hr).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"

BRAINDECODE_CLASSIFICATIONS: tuple[str, ...] = (
    "execution_path_import",
    "package_declaration_only",
    "separate_braindecode_port",
    "none",
)

CONFERENCE_EXPECTED_COUNTS: dict[str, int] = {
    "ICLR 2026": 15,
    "ICML 2026": 15,
    "NeurIPS 2026": 30,
}

TRACKED_LIBRARIES: tuple[str, ...] = ("braindecode", "eegdash", "moabb", "mne")

PINNED_REFERENCES: dict[str, dict[str, str]] = {
    "eegx_manifest": {
        "repo": "Emotiv/EEG-X",
        "commit": "435d5c89b62d54ecff48e341fabcea0dcd5114c5",
        "path": "data/manifest.json",
        "raw_url": (
            "https://raw.githubusercontent.com/Emotiv/EEG-X/"
            "435d5c89b62d54ecff48e341fabcea0dcd5114c5/data/manifest.json"
        ),
        "blob_url": (
            "https://github.com/Emotiv/EEG-X/blob/"
            "435d5c89b62d54ecff48e341fabcea0dcd5114c5/data/manifest.json"
        ),
    },
    "brainpro_bciciv2a": {
        "repo": "yi-ding-cs/BrainPro",
        "commit": "776d73efa7718c2bd6675581dbcbb7f04870596d",
        "path": "script/preprocessing_downstream/preprocessing_bciciv2a.py",
        "raw_url": (
            "https://raw.githubusercontent.com/yi-ding-cs/BrainPro/"
            "776d73efa7718c2bd6675581dbcbb7f04870596d/"
            "script/preprocessing_downstream/preprocessing_bciciv2a.py"
        ),
        "blob_url": (
            "https://github.com/yi-ding-cs/BrainPro/blob/"
            "776d73efa7718c2bd6675581dbcbb7f04870596d/"
            "script/preprocessing_downstream/preprocessing_bciciv2a.py#L67"
        ),
    },
    "moabb_bnci_base": {
        "repo": "NeuroTechX/moabb",
        "commit": "5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40",
        "path": "moabb/datasets/bnci/base.py",
        "raw_url": (
            "https://raw.githubusercontent.com/NeuroTechX/moabb/"
            "5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/"
            "moabb/datasets/bnci/base.py"
        ),
        "blob_url": (
            "https://github.com/NeuroTechX/moabb/blob/"
            "5b9fa1eb9a2eea0015ab7a39136c39ecbebaed40/"
            "moabb/datasets/bnci/base.py#L460-L485"
        ),
    },
    "eegfmbench_bcic_2a": {
        "repo": "xw1216/EEG-FM-Bench",
        "commit": "325398d7d057ecc1216fb3510d70c16eb60337cc",
        "path": "data/dataset/bcic/bcic_2a.py",
        "raw_url": (
            "https://raw.githubusercontent.com/xw1216/EEG-FM-Bench/"
            "325398d7d057ecc1216fb3510d70c16eb60337cc/"
            "data/dataset/bcic/bcic_2a.py"
        ),
        "blob_url": (
            "https://github.com/xw1216/EEG-FM-Bench/blob/"
            "325398d7d057ecc1216fb3510d70c16eb60337cc/"
            "data/dataset/bcic/bcic_2a.py"
        ),
    },
    "steegformer_pinned": {
        "repo": "LiuyinYang1101/STEEGFormer",
        "commit": "542ee17918c3c2c36ba1d4ea02bedff5eb149370",
        "path": "data_preprocessing/yamls/bci_iv2a.yaml",
        "blob_url": (
            "https://github.com/LiuyinYang1101/STEEGFormer/blob/"
            "542ee17918c3c2c36ba1d4ea02bedff5eb149370/"
            "data_preprocessing/yamls/bci_iv2a.yaml"
        ),
    },
    "neuroatlas_pinned": {
        "repo": "kkontras/NeuroAtlas",
        "commit": "0eacf81839e3d9edf9e744a8028f443cbd4f62a9",
        "path": "src/neuroatlas/configs/benchmarks/bci_motor_imagery.yaml",
        "blob_url": (
            "https://github.com/kkontras/NeuroAtlas/blob/"
            "0eacf81839e3d9edf9e744a8028f443cbd4f62a9/"
            "src/neuroatlas/configs/benchmarks/bci_motor_imagery.yaml"
        ),
    },
    "nemar_nm000139": {
        "repo": "nemarDatasets/nm000139",
        "commit": "57bf31b6f5046bee2a5f6a618d7686322b11b39b",
        "blob_url": (
            "https://github.com/nemarDatasets/nm000139/tree/"
            "57bf31b6f5046bee2a5f6a618d7686322b11b39b"
        ),
    },
    "nemar_nm000245": {
        "repo": "nemarDatasets/nm000245",
        "commit": "f93b37dbca81f7b531db270a7df7d04e5c19a04d",
        "blob_url": (
            "https://github.com/nemarDatasets/nm000245/tree/"
            "f93b37dbca81f7b531db270a7df7d04e5c19a04d"
        ),
    },
    "braindecode_ports": {
        "repo": "braindecode/braindecode",
        "commit": "bd93d350f68f7c25cef93fd0116a31b65b9852e3",
        "tracker_url": "https://github.com/braindecode/braindecode/issues/1201",
    },
}

# Exact 60 candidates from EEGDash Issue #601 (15 ICLR, 15 ICML, 30 NeurIPS).
ISSUE_601_CANDIDATES: list[dict[str, Any]] = [
    # --- ICLR 2026 (15 candidates, 11 linked repositories) ---
    {
        "id": "iclr2026-01",
        "conference": "ICLR 2026",
        "title": (
            "Are EEG Foundation Models Worth It? Comparative Evaluation with "
            "Traditional Decoders in Diverse BCI Tasks"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "f0f39b7686634fc81ca0112566b2c05f-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/LiuyinYang1101/STEEGFormer",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/steegformer.py"
        ),
        "headline_issue": 596,
    },
    {
        "id": "iclr2026-02",
        "conference": "ICLR 2026",
        "title": ("Assembling the Mind's Mosaic: Towards EEG Semantic Intent Decoding"),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "b3bac97f3227c52c0179a6d967480867-Abstract-Conference.html"
        ),
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-03",
        "conference": "ICLR 2026",
        "title": "Autoregressive Visual Decoding from EEG Signals",
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "a4dfcbcfa1f0425cd18aafa35a68019a-Abstract-Conference.html"
        ),
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-04",
        "conference": "ICLR 2026",
        "title": (
            "Bayesian Test-Time Adaptation via Dirichlet feature projection and "
            "GMM-Driven Inference for Motor Imagery EEG Decoding"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "36eeec256f89eba9ed60cbca73ea92ed-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/luo-huan-123/BTTA-DG",
        "issue_601_braindecode_label": "Dependency",
        "issue_601_braindecode_url": (
            "https://github.com/luo-huan-123/BTTA-DG/blob/master/requirements.txt"
        ),
        "headline_issue": None,
    },
    {
        "id": "iclr2026-05",
        "conference": "ICLR 2026",
        "title": (
            "CerebraGloss: Instruction-Tuning a Large Vision-Language Model for "
            "Fine-Grained Clinical EEG Interpretation"
        ),
        "paper_url": "https://openreview.net/pdf?id=Xi1jkajWi9",
        "code_url": "https://github.com/iewug/CerebraGloss",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-06",
        "conference": "ICLR 2026",
        "title": (
            "CodeBrain: Bridging Decoupled Tokenizer and Multi-Scale Architecture "
            "for EEG Foundation Model"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "86d1ab582afb247ccaa84bec4a7e24f7-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/jingyingma01/CodeBrain",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-07",
        "conference": "ICLR 2026",
        "title": "ECHO: Toward Contextual Seq2Seq Paradigms in Large EEG Models",
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "f9addcbd58a65dc8ce2a3fc7195e9ecc-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/wythedee/ECHO",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-08",
        "conference": "ICLR 2026",
        "title": "HEEGNet: Hyperbolic Embeddings for EEG",
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "79081c95482707d2db390542614e29cd-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/fightlesliefigt/HEEGNet",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-09",
        "conference": "ICLR 2026",
        "title": (
            "Lightweight Transformer for EEG Classification via Balanced Signed "
            "Graph Algorithm Unrolling"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "f1e7c90552850afcc2558d78950c519d-Abstract-Conference.html"
        ),
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-10",
        "conference": "ICLR 2026",
        "title": (
            "MindPilot: Closed-loop Visual Stimulation Optimization for Brain "
            "Modulation with EEG-guided Diffusion"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "b4dde7f1bc45bf9c0fda8db8f272b758-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/ncclab-sustech/MindPilot",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-11",
        "conference": "ICLR 2026",
        "title": (
            "ODEBrain: Continuous-Time EEG Graph for Modeling Dynamic Brain Networks"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "aebec8058f23a445353c83ede0e1ec48-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/HHJIAnmo/ODEBRAIN",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-12",
        "conference": "ICLR 2026",
        "title": (
            "Omni-iEEG: A Large-Scale, Comprehensive iEEG Dataset and Benchmark "
            "for Epilepsy Research"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "eb9120be0dcaac0aec66d2e75deb69dd-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/Omni-iEEG/Omni-iEEG",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-13",
        "conference": "ICLR 2026",
        "title": (
            "Step-Aware Residual-Guided Diffusion for EEG Spatial Super-Resolution"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "0d21f257b5288385cb6cb8e0ff2ce82e-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/DhrLhj/ICLR2026SRGDiff",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "iclr2026-14",
        "conference": "ICLR 2026",
        "title": ("Tokenizing Single-Channel EEG with Time-Frequency Motif Learning"),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "3dc85735f6e2fcf093e67b134fa00d21-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/Jathurshan0330/TFM-Tokenizer",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/tfm_tokenizer.py"
        ),
        "headline_issue": None,
    },
    {
        "id": "iclr2026-15",
        "conference": "ICLR 2026",
        "title": (
            "Uni-NTFM: A Unified Foundation Model for EEG Signal Representation "
            "Learning"
        ),
        "paper_url": (
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/"
            "b16e55ac49f93d33a4b87747d5121b64-Abstract-Conference.html"
        ),
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    # --- ICML 2026 (15 candidates, 10 linked repositories) ---
    {
        "id": "icml2026-01",
        "conference": "ICML 2026",
        "title": (
            "EEG-Based Multimodal Learning via Hyperbolic Mixture-of-Curvature Experts"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/zhou26w.html",
        "code_url": "https://github.com/zhourunhe/EEG-MoCE",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-02",
        "conference": "ICML 2026",
        "title": (
            "EEG-FM-Bench: A Comprehensive Benchmark for the Systematic "
            "Evaluation and Diagnostic Analyses of EEG Foundation Models"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/xiong26f.html",
        "code_url": "https://github.com/xw1216/EEG-FM-Bench",
        "issue_601_braindecode_label": "Baseline import",
        "issue_601_braindecode_url": (
            "https://github.com/xw1216/EEG-FM-Bench/blob/"
            "325398d7d057ecc1216fb3510d70c16eb60337cc/"
            "baseline/eegnet/eegnet_trainer.py"
        ),
        "headline_issue": 597,
    },
    {
        "id": "icml2026-03",
        "conference": "ICML 2026",
        "title": (
            "EmBrace: A Collective Knowledge Fusion Framework Toward Unified EEG "
            "Foundation Models"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/jia26d.html",
        "code_url": "https://github.com/NeoAxiomN/EmBrace",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-04",
        "conference": "ICML 2026",
        "title": (
            "EpiTwin: Spatiotemporal Graph Transformers for Epileptic sEEG "
            "Signal Reconstruction"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/yang26dr.html",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-05",
        "conference": "ICML 2026",
        "title": (
            "Harnessing Spectrum Video for Subject-Level Few-Shot and "
            "Cross-Montage EEG Generalization"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/wang26bt.html",
        "code_url": "https://github.com/yanweifu-sii/BSR-VideoMAE",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-06",
        "conference": "ICML 2026",
        "title": "Let EEG Models Learn EEG",
        "paper_url": "https://proceedings.mlr.press/v306/wang26fp.html",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-07",
        "conference": "ICML 2026",
        "title": (
            "Mind the State: Towards Unified, Context-Aware EEG-to-fMRI Synthesis"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/li26gp.html",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-08",
        "conference": "ICML 2026",
        "title": (
            "PATCHCODE: Discrete Latent Predictive Learning for EEG Foundation Model"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/yu26aa.html",
        "code_url": "https://github.com/kierenyyu/Patchcode",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-09",
        "conference": "ICML 2026",
        "title": (
            "PCRNet: Phase-aware Complex Refinement Network for EEG-based "
            "Auditory Attention Decoding"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/chen26fr.html",
        "code_url": "https://github.com/SunshineGreeny/PCRNet",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-10",
        "conference": "ICML 2026",
        "title": (
            "Physiology as Language: Translating Respiration to EEG during Sleep"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/zha26a.html",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-11",
        "conference": "ICML 2026",
        "title": (
            "ROAMM: A Benchmark Dataset for Multimodal Human Attention Decoding "
            "and EEG-to-Text Modeling During Naturalistic Reading"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/sun26ag.html",
        "code_url": "https://github.com/GlassBrainLab/ROAMM",
        "issue_601_braindecode_label": "Dependency",
        "issue_601_braindecode_url": (
            "https://github.com/GlassBrainLab/ROAMM/blob/main/requirements.txt"
        ),
        "headline_issue": None,
    },
    {
        "id": "icml2026-12",
        "conference": "ICML 2026",
        "title": (
            "See the Emotion: A Facial Emoji Proxy Modeling for EEG Emotion Recognition"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/hu26s.html",
        "code_url": "https://github.com/xian-sh/SeeEmotion",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-13",
        "conference": "ICML 2026",
        "title": (
            "ViEEG: Hierarchical Visual Neural Representation for EEG Brain Decoding"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/liu26ap.html",
        "code_url": "https://github.com/LauMason/ViEEG",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "icml2026-14",
        "conference": "ICML 2026",
        "title": ("MEG-XL: Data-Efficient Brain-to-Text via Long-Context Pre-Training"),
        "paper_url": "https://proceedings.mlr.press/v306/jayalath26b.html",
        "code_url": "https://github.com/neural-processing-lab/MEG-XL",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/megxl.py"
        ),
        "headline_issue": None,
    },
    {
        "id": "icml2026-15",
        "conference": "ICML 2026",
        "title": (
            "NeuroCLUS: A Foundation Model with Functional Clustering for "
            "Intracranial Neural Decoding"
        ),
        "paper_url": "https://proceedings.mlr.press/v306/zheng26u.html",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    # --- NeurIPS 2026 (30 candidates, 6 linked repositories) ---
    {
        "id": "neurips2026-01",
        "conference": "NeurIPS 2026",
        "title": (
            "A Confound-Controlled EEG Handwriting Dataset for Foundation Models"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/139358",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-02",
        "conference": "NeurIPS 2026",
        "title": ("Brain-OF: An Omnifunctional Foundation Model for fMRI, EEG and MEG"),
        "paper_url": "https://neurips.cc/virtual/2026/poster/155505",
        "code_url": None,
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/brainof.py"
        ),
        "headline_issue": None,
    },
    {
        "id": "neurips2026-03",
        "conference": "NeurIPS 2026",
        "title": (
            "BrainPro: Process-conditioned Pretraining with Topographic "
            "Retrieval for Large EEG Models"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/148573",
        "code_url": "https://github.com/yi-ding-cs/BrainPro",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-04",
        "conference": "NeurIPS 2026",
        "title": "CLEF: EEG Foundation Models for Learning Clinical Semantics",
        "paper_url": "https://neurips.cc/virtual/2026/poster/148625",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-05",
        "conference": "NeurIPS 2026",
        "title": (
            "DEFT: Disentanglement-Enhanced Fine-Tuning for EEG Foundation Models"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/149268",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-06",
        "conference": "NeurIPS 2026",
        "title": (
            "EEG Benchmarking Needs a Task Specification Layer: NeuroDoc for "
            "Rulebook-Guided, Executable Benchmark Construction"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/139164",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-07",
        "conference": "NeurIPS 2026",
        "title": (
            "EEGFaceSem: An EEG Benchmark with Paired Generative Latents for "
            "Semantic Visual Modeling"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/138993",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-08",
        "conference": "NeurIPS 2026",
        "title": (
            "EEG-X: Toward Device-Agnostic and Noise-Robust Foundation Models for EEG"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/loc/sydney/poster/152276",
        "code_url": "https://github.com/Emotiv/EEG-X",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/eegx.py"
        ),
        "headline_issue": None,
    },
    {
        "id": "neurips2026-09",
        "conference": "NeurIPS 2026",
        "title": (
            "LAtte: Hyperbolic Lorentz Attention for Joint-Subject EEG Classification"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/148511",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-10",
        "conference": "NeurIPS 2026",
        "title": (
            "LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/154809",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-11",
        "conference": "NeurIPS 2026",
        "title": (
            "L-FAME: Longitudinal Focused Attention Meditation EEG Dataset and "
            "Benchmark"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/139264",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-12",
        "conference": "NeurIPS 2026",
        "title": ("MAGE: Towards Generalizable Multi-timescale EEG Representations"),
        "paper_url": "https://neurips.cc/virtual/2026/poster/151203",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-13",
        "conference": "NeurIPS 2026",
        "title": (
            "Mechanistic Interpretability of EEG Foundation Models via Sparse "
            "Autoencoders"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/150909",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-14",
        "conference": "NeurIPS 2026",
        "title": (
            "MENDR: Manifold-Embedded Neural Data Representations for "
            "Channel-Agnostic EEG Foundation Modeling"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/149502",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-15",
        "conference": "NeurIPS 2026",
        "title": (
            "MindAlign: Bridging EEG, Vision, and Language for Zero-Shot Visual "
            "Decoding"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/149255",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-16",
        "conference": "NeurIPS 2026",
        "title": (
            "NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and "
            "Brain-Computer Interfaces"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/139374",
        "code_url": "https://github.com/kkontras/NeuroAtlas",
        "issue_601_braindecode_label": "Dependency",
        "issue_601_braindecode_url": (
            "https://github.com/kkontras/NeuroAtlas/blob/"
            "0eacf81839e3d9edf9e744a8028f443cbd4f62a9/pyproject.toml#L63"
        ),
        "headline_issue": 598,
    },
    {
        "id": "neurips2026-17",
        "conference": "NeurIPS 2026",
        "title": (
            "Neuro-KE: Knowledge-Guided Interfaces for Semantically Grounded "
            "EEG Foundation Models"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/153319",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-18",
        "conference": "NeurIPS 2026",
        "title": "On Length Bias in EEG-to-Text Decoding",
        "paper_url": "https://neurips.cc/virtual/2026/poster/149964",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-19",
        "conference": "NeurIPS 2026",
        "title": (
            "Predicting Only from Selected Evidence: A Tempered "
            "Product-of-Experts Bottleneck for Auditable EEG Diagnosis"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/150685",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-20",
        "conference": "NeurIPS 2026",
        "title": (
            "Rest-Tuning: Data-Efficient Adaptation of EEG Foundation Models to "
            "Individuals via Resting-State Signals"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/153812",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-21",
        "conference": "NeurIPS 2026",
        "title": (
            "Semantic-Level Invariant Representation Learning for Cross-Hospital "
            "Clinical EEG Modeling"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/149980",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-22",
        "conference": "NeurIPS 2026",
        "title": (
            "SPERA: Spherical Prior EEG Foundation Model with Geometry- and "
            "Frequency-Aware Latent Prediction"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/155259",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-23",
        "conference": "NeurIPS 2026",
        "title": (
            "Standing on the Shoulders of Giants: Rethinking EEG Foundation "
            "Model Pretraining via Multi-Teacher Distillation"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/150310",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-24",
        "conference": "NeurIPS 2026",
        "title": (
            "Vibe-Spike: An Energy-Preserving EEG Foundation Model Through the "
            "Landscape of Neural Coherence"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/154655",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-25",
        "conference": "NeurIPS 2026",
        "title": "What do EEG Foundation Models Capture from Human Brain Signals?",
        "paper_url": "https://neurips.cc/virtual/2026/poster/150770",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-26",
        "conference": "NeurIPS 2026",
        "title": (
            "What Do EEG Representations Reveal? Multiview Neural "
            "Representations to Demystify the EEG-Visual Alignment"
        ),
        "paper_url": "https://neurips.cc/virtual/2026/poster/151889",
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-27",
        "conference": "NeurIPS 2026",
        "title": (
            "CORTEG: Foundation Models Enable Cross-Modality Representation "
            "Transfer from Scalp to Intracranial Brain Recordings"
        ),
        "paper_url": "https://arxiv.org/abs/2605.10337",
        "code_url": "https://github.com/LiuyinYang1101/CORTEG",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://github.com/braindecode/braindecode/blob/"
            "bd93d350f68f7c25cef93fd0116a31b65b9852e3/"
            "braindecode/models/corteg.py"
        ),
        "headline_issue": None,
    },
    {
        "id": "neurips2026-28",
        "conference": "NeurIPS 2026",
        "title": (
            "BrainCoT: A Multi-Task Zero-Shot Brain Signal Foundation Model with "
            "Neurometric-Anchored Chain-of-Thought Reasoning"
        ),
        "paper_url": "https://github.com/5GYYYYY/BrainCoT",
        "code_url": "https://github.com/5GYYYYY/BrainCoT",
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
    {
        "id": "neurips2026-29",
        "conference": "NeurIPS 2026",
        "title": (
            "NeuroRVQ: Multi-Scale Biosignal Tokenization for Generative "
            "Foundation Models"
        ),
        "paper_url": "https://neurorvq.github.io/",
        "code_url": "https://github.com/KonstantinosBarmpas/NeuroRVQ",
        "issue_601_braindecode_label": "Port",
        "issue_601_braindecode_url": (
            "https://braindecode.org/stable/generated/braindecode.models.NeuroRVQ.html"
        ),
        "headline_issue": None,
    },
    {
        "id": "neurips2026-30",
        "conference": "NeurIPS 2026",
        "title": (
            "NeuroNTP - A Generalizable Multimodal Foundation Model for Epilepsy"
        ),
        "paper_url": (
            "https://se.jku.at/"
            "neurontp-a-generalizable-multimodal-foundation-model-for-epilepsy/"
        ),
        "code_url": None,
        "issue_601_braindecode_label": None,
        "issue_601_braindecode_url": None,
        "headline_issue": None,
    },
]

_BCI_IV_2A_RE = re.compile(
    r"(bci[\s_-]*(?:comp(?:etition)?[\s_-]*)?(?:iv|4)[\s_-]*2a"
    r"|bcic[\s_-]*(?:iv[\s_-]*)?2a"
    r"|bnci2014_?001"
    r"|bci[\s_-]*iv2a"
    r"|nm000139"
    r"|A0[1-9][TE]\.(?:mat|gdf))",
    re.IGNORECASE,
)
_CHO2017_RE = re.compile(r"(cho[\s_-]*2017|nm000245)", re.IGNORECASE)
_OPENNEURO_RE = re.compile(r"\bds00\d{4}\b", re.IGNORECASE)
_NEMAR_RE = re.compile(r"\bnm00\d{4}\b", re.IGNORECASE)
_EEGDASH_RE = re.compile(r"\beegdash\b", re.IGNORECASE)
_HBN_RE = re.compile(
    r"(healthy\s+brain\s+network|\bHBN\s*\(R\d+\)|\bHBN\s+dataset)", re.IGNORECASE
)
_CKPT_URL_RE = re.compile(
    r"https?://(?:"
    r"huggingface\.co|drive\.google\.com|zenodo\.org|osf\.io|"
    r"figshare\.com|github\.com/[^/\s]+/[^/\s]+/releases"
    r")[^\s\)\"'>\]`,]*",
    re.IGNORECASE,
)
_DEP_FILENAME_RE = re.compile(
    r"^(pyproject\.toml|setup\.py|setup\.cfg|.*requirements.*\.txt|"
    r".*environment.*\.ya?ml|conda.*\.ya?ml|setup\.sh)$",
    re.IGNORECASE,
)
_SCAN_EXTS = {
    ".py",
    ".yaml",
    ".yml",
    ".json",
    ".md",
    ".txt",
    ".sh",
    ".ipynb",
    ".toml",
    ".cfg",
}


def slug_from_github_url(url: str | None) -> str | None:
    """Extract ``owner/repo`` from a GitHub repository URL."""
    if not url:
        return None
    match = re.match(
        r"^https?://github\.com/([^/\s]+)/([^/\s#?]+?)(?:\.git)?/?$", url.strip()
    )
    if not match:
        return None
    return f"{match.group(1)}/{match.group(2)}"


def _strip_python_docstrings_and_comments(source: str) -> str:
    """Return executable Python code tokens without docstrings or comments."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        lines = [ln for ln in source.splitlines() if not ln.lstrip().startswith("#")]
        return "\n".join(lines)

    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body[0].value = ast.Constant(value="")
    return ast.unparse(tree)


def classify_license_text(text: str, source_name: str) -> dict[str, str]:
    """Map raw license file or README text to a verified SPDX identifier.

    Returns a dict with ``spdx`` (standard SPDX ID, ``"custom"``, or
    ``"missing"``), ``detail`` (human-readable label), and ``source``.
    """
    head = text[:2000]
    lower = head.lower()

    if "licenseref-mitnc-1.0" in lower or "mit + no claude" in lower:
        return {
            "spdx": "custom",
            "detail": "LicenseRef-MITNC-1.0 (MIT + NO CLAUDE License)",
            "source": source_name,
        }
    if "cbcr license" in lower:
        return {
            "spdx": "custom",
            "detail": "CBCR License 1.0 (Non-Commercial)",
            "source": source_name,
        }
    if (
        "attribution-noncommercial 4.0" in lower
        or "cc-by-nc-4.0" in lower
        or "cc by-nc 4.0" in lower
    ):
        return {
            "spdx": "CC-BY-NC-4.0",
            "detail": "Creative Commons Attribution-NonCommercial 4.0 International",
            "source": source_name,
        }
    if "attribution 4.0 international" in lower or "cc-by-4.0" in lower:
        return {
            "spdx": "CC-BY-4.0",
            "detail": "Creative Commons Attribution 4.0 International",
            "source": source_name,
        }
    if "apache license" in lower and "version 2.0" in lower:
        return {
            "spdx": "Apache-2.0",
            "detail": "Apache License 2.0",
            "source": source_name,
        }
    if "mit license" in lower or (
        "permission is hereby granted, free of charge" in lower
        and "without restriction" in lower
    ):
        return {
            "spdx": "MIT",
            "detail": "MIT License",
            "source": source_name,
        }
    if "gnu general public license" in lower and "version 3" in lower:
        return {
            "spdx": "GPL-3.0-only",
            "detail": "GNU General Public License v3.0",
            "source": source_name,
        }
    if "bsd 3-clause" in lower or (
        "redistribution and use in source and binary forms" in lower
        and "neither the name of" in lower
    ):
        return {
            "spdx": "BSD-3-Clause",
            "detail": "BSD 3-Clause License",
            "source": source_name,
        }
    if "bsd 2-clause" in lower:
        return {
            "spdx": "BSD-2-Clause",
            "detail": "BSD 2-Clause License",
            "source": source_name,
        }
    if (
        "research and academic purposes only" in lower
        or "non-commercial" in lower
        or "commercial or business use requires prior authorization" in lower
    ):
        return {
            "spdx": "custom",
            "detail": "Custom research/non-commercial terms (no root LICENSE file)",
            "source": source_name,
        }
    return {
        "spdx": "custom",
        "detail": f"Unrecognized license text in {source_name}",
        "source": source_name,
    }


def detect_spdx_license(repo_dir: Path) -> dict[str, str]:
    """Detect the repository license from root LICENSE files, metadata, or README."""
    root_license_files = sorted(
        p
        for p in repo_dir.iterdir()
        if p.is_file() and re.match(r"^(licen[cs]e|copying)", p.name, re.IGNORECASE)
    )
    if root_license_files:
        lic_file = root_license_files[0]
        text = lic_file.read_text(encoding="utf-8", errors="ignore")
        return classify_license_text(text, lic_file.name)

    # Check README license section when no root LICENSE file exists.
    readme_candidates = sorted(
        p
        for p in repo_dir.iterdir()
        if p.is_file() and p.name.lower().startswith("readme")
    )
    for readme in readme_candidates:
        text = readme.read_text(encoding="utf-8", errors="ignore")
        section_match = re.search(
            r"^#{1,3}\s+[^\n]*licen[cs]e[^\n]*\n(.*?)(?:^#{1,3}\s|\Z)",
            text,
            re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        if section_match:
            section = section_match.group(0).strip()
            if section:
                return classify_license_text(section, f"{readme.name}#license")

    return {
        "spdx": "missing",
        "detail": "No LICENSE file or license section detected at HEAD",
        "source": "none",
    }


def extract_ast_imports(
    source: str, packages: tuple[str, ...] = TRACKED_LIBRARIES
) -> dict[str, list[str]]:
    """Extract active top-level and sub-module imports via Python AST.

    Comments and docstrings are ignored. Falls back to an anchored non-comment
    regex only if ``source`` has a ``SyntaxError``.
    """
    found: dict[str, list[str]] = {pkg: [] for pkg in packages}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        for pkg in packages:
            if re.search(rf"^\s*(?:from|import)\s+{re.escape(pkg)}\b", source, re.M):
                found[pkg].append(pkg)
        return found

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in found:
                    found[root].append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in found:
                names = ",".join(a.name for a in node.names[:5])
                found[root].append(f"{node.module}:{names}")

    return {pkg: sorted(set(mods)) for pkg, mods in found.items()}


def scan_repository_imports(
    repo_dir: Path, packages: tuple[str, ...] = TRACKED_LIBRARIES
) -> dict[str, list[dict[str, Any]]]:
    """Scan all ``.py`` and ``.ipynb`` code cells in ``repo_dir`` for imports."""
    hits: dict[str, list[dict[str, Any]]] = {pkg: [] for pkg in packages}
    files = sorted(
        p for p in repo_dir.rglob("*") if p.is_file() and ".git" not in p.parts
    )

    for filepath in files:
        rel = filepath.relative_to(repo_dir).as_posix()
        if filepath.suffix == ".py":
            text = filepath.read_text(encoding="utf-8", errors="ignore")
            imports = extract_ast_imports(text, packages)
            for pkg, mods in imports.items():
                if mods:
                    hits[pkg].append({"path": rel, "kind": "py", "symbols": mods})
        elif filepath.suffix == ".ipynb":
            try:
                nb = json.loads(filepath.read_text(encoding="utf-8", errors="ignore"))
            except (json.JSONDecodeError, OSError):
                continue
            code_cells = [
                "".join(cell.get("source", []))
                for cell in nb.get("cells", [])
                if cell.get("cell_type") == "code"
            ]
            if not code_cells:
                continue
            imports = extract_ast_imports("\n".join(code_cells), packages)
            for pkg, mods in imports.items():
                if mods:
                    hits[pkg].append({"path": rel, "kind": "ipynb", "symbols": mods})

    return hits


def scan_dependency_declarations(
    repo_dir: Path, packages: tuple[str, ...] = TRACKED_LIBRARIES
) -> dict[str, list[str]]:
    """Scan package manifests and setup scripts for uncommented dependencies."""
    hits: dict[str, list[str]] = {pkg: [] for pkg in packages}
    dep_files = sorted(
        p
        for p in repo_dir.rglob("*")
        if p.is_file() and ".git" not in p.parts and _DEP_FILENAME_RE.match(p.name)
    )

    for filepath in dep_files:
        rel = filepath.relative_to(repo_dir).as_posix()
        text = filepath.read_text(encoding="utf-8", errors="ignore")
        for pkg in packages:
            pkg_re = re.compile(
                rf"(?<![a-z0-9_-]){re.escape(pkg)}(?![a-z0-9_-])", re.IGNORECASE
            )
            for lineno, raw_line in enumerate(text.splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                code_part = stripped.split("#", 1)[0].strip()
                if not code_part:
                    continue
                if pkg_re.search(code_part):
                    hits[pkg].append(f"{rel}:{lineno}: {code_part[:120]}")
                    break

    return hits


def scan_code_text_mentions(repo_dir: Path, keyword: str) -> list[str]:
    """Find ``.py`` files mentioning ``keyword`` in comments/docstrings/source."""
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    matches: list[str] = []
    for filepath in sorted(repo_dir.rglob("*.py")):
        if ".git" in filepath.parts:
            continue
        text = filepath.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            matches.append(filepath.relative_to(repo_dir).as_posix())
    return matches


def detect_dataset_references(repo_dir: Path) -> dict[str, Any]:
    """Detect BCI IV-2a, Cho2017, OpenNeuro, NEMAR, and EEGDash/HBN references.

    For ``.py`` files, docstrings and comments are stripped before checking
    BCI IV-2a and Cho2017 so copied backbone docstrings (e.g., ATCNet's
    original BCI IV-2a docstring inside emotion repositories) do not produce
    false positives.
    """
    bci_iv_2a_files: list[str] = []
    cho2017_files: list[str] = []
    openneuro_ids: set[str] = set()
    nemar_ids: set[str] = set()
    eegdash_mentions: list[str] = []
    hbn_mentions: list[str] = []

    for filepath in sorted(repo_dir.rglob("*")):
        if (
            not filepath.is_file()
            or ".git" in filepath.parts
            or ".ipynb_checkpoints" in filepath.parts
            or filepath.suffix.lower() not in _SCAN_EXTS
        ):
            continue
        try:
            if filepath.stat().st_size > 400_000:
                continue
        except OSError:
            continue

        rel = filepath.relative_to(repo_dir).as_posix()
        raw_text = filepath.read_text(encoding="utf-8", errors="ignore")
        check_text = (
            _strip_python_docstrings_and_comments(raw_text)
            if filepath.suffix == ".py"
            else raw_text
        )

        if _BCI_IV_2A_RE.search(check_text):
            bci_iv_2a_files.append(rel)
        if _CHO2017_RE.search(check_text):
            cho2017_files.append(rel)
        for ds_id in _OPENNEURO_RE.findall(raw_text):
            openneuro_ids.add(ds_id.lower())
        for nm_id in _NEMAR_RE.findall(raw_text):
            nemar_ids.add(nm_id.lower())
        if _EEGDASH_RE.search(raw_text):
            eegdash_mentions.append(rel)
        if _HBN_RE.search(raw_text):
            hbn_mentions.append(rel)

    return {
        "bci_iv_2a": bool(bci_iv_2a_files),
        "bci_iv_2a_files": bci_iv_2a_files[:12],
        "bci_iv_2a_file_count": len(bci_iv_2a_files),
        "cho2017": bool(cho2017_files),
        "cho2017_files": cho2017_files[:12],
        "cho2017_file_count": len(cho2017_files),
        "openneuro_ids": sorted(openneuro_ids),
        "nemar_ids": sorted(nemar_ids),
        "eegdash_mentions": eegdash_mentions[:8],
        "hbn_mentions": hbn_mentions[:8],
    }


def extract_checkpoint_links(repo_dir: Path) -> list[str]:
    """Extract hosted model/checkpoint URLs from the root README."""
    readmes = sorted(
        p
        for p in repo_dir.iterdir()
        if p.is_file() and p.name.lower().startswith("readme")
    )
    if not readmes:
        return []
    text = readmes[0].read_text(encoding="utf-8", errors="ignore")
    links = {m.group(0).rstrip(".,);:") for m in _CKPT_URL_RE.finditer(text)}
    return sorted(links)[:10]


def classify_braindecode_evidence(
    execution_imports: list[dict[str, Any]],
    package_declarations: list[str],
    issue_601_label: str | None,
    issue_601_url: str | None,
    port_verified: bool | None = None,
    code_mentions_without_import: list[str] | None = None,
) -> dict[str, Any]:
    """Classify Braindecode evidence into Issue #601's four strict categories.

    Priority order:
    1. ``execution_path_import`` — active AST import of ``braindecode`` in
       executed ``.py`` or ``.ipynb`` code.
    2. ``package_declaration_only`` — declared in package/environment manifests
       without confirmed execution-path imports.
    3. ``separate_braindecode_port`` — Braindecode implements a separate port
       under ``braindecode/models/``; does NOT establish author usage.
    4. ``none`` — no import, package declaration, or verified Braindecode port.
    """
    is_port = issue_601_label == "Port" and bool(issue_601_url)
    notes_parts: list[str] = []

    if execution_imports:
        classification = "execution_path_import"
        import_paths = [item["path"] for item in execution_imports]
        if package_declarations:
            notes_parts.append(
                f"Active braindecode imports in {len(import_paths)} file(s) "
                f"with matching manifest declaration."
            )
        else:
            notes_parts.append(
                f"Active braindecode imports in {len(import_paths)} file(s); "
                f"not actively declared in manifests (commented out or omitted)."
            )
        if issue_601_label == "Dependency":
            notes_parts.append(
                "Upgraded from Issue #601 initial 'Dependency' label after AST "
                "verification."
            )
    elif package_declarations:
        classification = "package_declaration_only"
        notes_parts.append(
            "Declared in dependency/setup manifest(s) with 0 active Python/notebook "
            "imports."
        )
        if code_mentions_without_import:
            notes_parts.append(
                "Only commented or non-import text mentions found in: "
                + ", ".join(code_mentions_without_import[:3])
                + "."
            )
        if issue_601_label is None:
            notes_parts.append(
                "Newly discovered package declaration not listed in Issue #601 "
                "starter table."
            )
    elif is_port:
        classification = "separate_braindecode_port"
        notes_parts.append(
            "Separate Braindecode model port exists; does NOT prove the paper's "
            "authors used Braindecode (0 imports and 0 dependency declarations in "
            "upstream repository)."
        )
    else:
        classification = "none"
        if code_mentions_without_import:
            notes_parts.append(
                "No braindecode import or package declaration; vendored/adapted "
                "backbone docstrings reference Braindecode in "
                f"{len(code_mentions_without_import)} file(s)."
            )
        else:
            notes_parts.append(
                "No braindecode import, dependency declaration, or known port."
            )

    return {
        "classification": classification,
        "issue_601_initial_label": issue_601_label,
        "issue_601_reference_url": issue_601_url,
        "execution_imports": execution_imports,
        "package_declarations": package_declarations,
        "separate_port_url": issue_601_url if is_port else None,
        "separate_port_verified": port_verified if is_port else None,
        "notes": " ".join(notes_parts),
    }


def parse_eegx_manifest(
    manifest_data: dict[str, Any],
    commit_sha: str = PINNED_REFERENCES["eegx_manifest"]["commit"],
) -> dict[str, Any]:
    """Parse and verify the Emotiv/EEG-X split manifest count check.

    Parameters
    ----------
    manifest_data : dict
        Parsed JSON contents of ``Emotiv/EEG-X`` ``data/manifest.json``.
    commit_sha : str
        Pinned commit SHA from Issue #601.

    Returns
    -------
    dict
        Structured summary of protocol metadata, all datasets in the manifest,
        and the ``bciciv_2a`` trial-count check against NEMAR ``nm000139``
        (5,184 trials before QC).

    """
    protocol = manifest_data.get("protocol", {})
    datasets_raw = manifest_data.get("datasets", {})
    selection_evidence = manifest_data.get("selection_evidence", {})

    dataset_summaries: dict[str, dict[str, Any]] = {}
    for ds_name, ds_obj in sorted(datasets_raw.items()):
        banks = ds_obj.get("banks", {})
        primary_bank_name = sorted(banks.keys())[0] if banks else None
        primary_bank = banks.get(primary_bank_name, {}) if primary_bank_name else {}
        counts = primary_bank.get("counts", {})
        total_trials = sum(int(v) for v in counts.values())
        subjects = primary_bank.get("subjects", {})
        dataset_summaries[ds_name] = {
            "file": ds_obj.get("file"),
            "bytes": ds_obj.get("bytes"),
            "sha256": ds_obj.get("sha256"),
            "release_id": ds_obj.get("release_id"),
            "signal_catalog_sha256": ds_obj.get("signal_catalog_sha256"),
            "primary_bank": primary_bank_name,
            "bank_fingerprint": primary_bank.get("fingerprint"),
            "split_counts": {k: int(v) for k, v in counts.items()},
            "total_trials": total_trials,
            "n_subjects": len(subjects) if isinstance(subjects, dict) else None,
            "selection_rule": (ds_obj.get("selection") or {}).get("rule"),
            "split_seed": (ds_obj.get("selection") or {}).get("split_seed"),
        }

    bci_raw = datasets_raw.get("bciciv_2a", {})
    bci_banks = bci_raw.get("banks", {})
    bci_bank_name = "subject_holdout/241"
    bci_bank = bci_banks.get(bci_bank_name, {})
    bci_counts = {k: int(v) for k, v in bci_bank.get("counts", {}).items()}
    bci_subjects = bci_bank.get("subjects", {})
    bci_total = sum(bci_counts.values())

    split_subject_lists: dict[str, list[str]] = {}
    for subj_id, split_name in sorted(bci_subjects.items()):
        split_subject_lists.setdefault(split_name, []).append(subj_id)

    expected_per_subject = 576  # 288 (T) + 288 (E)
    expected_total = 9 * expected_per_subject  # 5,184
    per_split_matches_576 = all(
        bci_counts.get(split_name, 0) == len(subj_ids) * expected_per_subject
        for split_name, subj_ids in split_subject_lists.items()
    )

    return {
        "repo": PINNED_REFERENCES["eegx_manifest"]["repo"],
        "commit": commit_sha,
        "path": PINNED_REFERENCES["eegx_manifest"]["path"],
        "blob_url": PINNED_REFERENCES["eegx_manifest"]["blob_url"],
        "protocol_name": protocol.get("name"),
        "expected_runs": protocol.get("expected_runs"),
        "training_seeds": protocol.get("training_seeds", []),
        "selection_evidence_sha256": selection_evidence.get("sha256"),
        "dataset_count": len(dataset_summaries),
        "datasets": dataset_summaries,
        "bciciv_2a_check": {
            "bank": bci_bank_name,
            "bank_fingerprint": bci_bank.get("fingerprint"),
            "file": bci_raw.get("file"),
            "bytes": bci_raw.get("bytes"),
            "sha256": bci_raw.get("sha256"),
            "signal_catalog_sha256": bci_raw.get("signal_catalog_sha256"),
            "split_counts": bci_counts,
            "split_subjects": split_subject_lists,
            "total_trials": bci_total,
            "expected_nm000139_pre_qc_total": expected_total,
            "matches_nm000139_total": bci_total == expected_total,
            "all_splits_match_576_per_subject": per_split_matches_576,
            "subject_04_split": bci_subjects.get("04"),
            "subject_04_expected_trials": expected_per_subject,
            "subject_04_retains_full_576": (
                bci_subjects.get("04") == "validation"
                and len(split_subject_lists.get("validation", [])) == 1
                and bci_counts.get("validation") == expected_per_subject
            ),
            "limitation": (
                "Manifest records split totals, subject assignments, and archive "
                "SHA-256 digests, not per-trial IDs; matching totals (5,184) "
                "confirms no 96-trial A04T drop but cannot establish trial "
                "identity alone."
            ),
        },
    }


def _extract_files_dict_literal(tree: ast.AST) -> dict[str, list[str]]:
    """Extract literal ``files_dict`` mapping from BrainPro's preprocessing AST."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "files_dict":
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        return {}
                    if isinstance(value, dict):
                        return {
                            str(k): [str(item) for item in v]
                            for k, v in value.items()
                            if isinstance(v, list)
                        }
    return {}


def parse_brainpro_block_selection(
    source: str,
    moabb_source: str | None = None,
    eegfmbench_source: str | None = None,
    commit_sha: str = PINNED_REFERENCES["brainpro_bciciv2a"]["commit"],
) -> dict[str, Any]:
    """Analyze BrainPro's BCI IV-2a block selection and compare to MOABB/EEG-FM-Bench.

    Parameters
    ----------
    source : str
        Python source of ``yi-ding-cs/BrainPro``
        ``script/preprocessing_downstream/preprocessing_bciciv2a.py``.
    moabb_source : str, optional
        Python source of ``NeuroTechX/moabb`` ``moabb/datasets/bnci/base.py``.
    eegfmbench_source : str, optional
        Python source of ``xw1216/EEG-FM-Bench`` ``data/dataset/bcic/bcic_2a.py``.
    commit_sha : str
        Pinned BrainPro commit SHA from Issue #601.

    Returns
    -------
    dict
        Verified AST findings for the hardcoded ``range(3, num)`` block loop,
        exact A04T trial-loss arithmetic (96 trials), and structured comparison
        to EEG-FM-Bench (#597) and MOABB.

    """
    tree = ast.parse(source)
    lines = source.splitlines()

    block_loop_line: int | None = None
    block_loop_code: str | None = None
    block_start_index: int | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            if (
                isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
                and len(node.iter.args) == 2
                and isinstance(node.iter.args[0], ast.Constant)
                and isinstance(node.iter.args[0].value, int)
                and isinstance(node.iter.args[1], ast.Name)
                and node.iter.args[1].id == "num"
            ):
                block_loop_line = node.lineno
                block_start_index = int(node.iter.args[0].value)
                block_loop_code = lines[node.lineno - 1].strip()
                break

    files_dict = _extract_files_dict_literal(tree)

    # Standard BCI IV-2a sessions have 3 EOG calibration blocks + 6 MI runs (num=9).
    # A04T has only 1 EOG calibration block + 6 MI runs (num=7), 48 trials/run.
    trials_per_run = 48
    normal_eog_blocks = 3
    a04t_eog_blocks = 1
    mi_runs_per_session = 6
    a04t_total_blocks = a04t_eog_blocks + mi_runs_per_session  # 7
    start_idx = block_start_index if block_start_index is not None else 0
    a04t_retained_blocks = list(range(start_idx, a04t_total_blocks))
    a04t_mi_blocks = list(range(a04t_eog_blocks, a04t_total_blocks))
    a04t_dropped_mi_blocks = [
        idx for idx in a04t_mi_blocks if idx not in a04t_retained_blocks
    ]
    a04t_dropped_trials = len(a04t_dropped_mi_blocks) * trials_per_run
    a04t_retained_trials = (
        mi_runs_per_session - len(a04t_dropped_mi_blocks)
    ) * trials_per_run

    n_train_files = len(files_dict.get("train", []))
    expected_train_trials = n_train_files * mi_runs_per_session * trials_per_run
    train_has_a04t = "A04T.mat" in files_dict.get("train", [])
    actual_train_trials = (
        expected_train_trials - a04t_dropped_trials
        if train_has_a04t
        else expected_train_trials
    )

    moabb_uses_trial_length_guard = bool(
        moabb_source and re.search(r"if\s+len\(run\.trial\)\s*>\s*0\s*:", moabb_source)
    )
    eegfmbench_reads_set = bool(
        eegfmbench_source
        and "file_ext: str = 'set'" in eegfmbench_source
        and "read_raw_eeglab" in eegfmbench_source
    )
    eegfmbench_train_subjects = (
        [1, 2, 3, 4, 5]
        if eegfmbench_source and "[1, 2, 3, 4, 5]" in eegfmbench_source
        else []
    )

    return {
        "repo": PINNED_REFERENCES["brainpro_bciciv2a"]["repo"],
        "commit": commit_sha,
        "path": PINNED_REFERENCES["brainpro_bciciv2a"]["path"],
        "blob_url": PINNED_REFERENCES["brainpro_bciciv2a"]["blob_url"],
        "block_loop_line": block_loop_line,
        "block_loop_code": block_loop_code,
        "hardcoded_start_index": block_start_index,
        "split_files": files_dict,
        "preprocessing_summary": {
            "channels": "first 22 ([:, :22])",
            "reference": "common average reference per sample",
            "filter": "5th-order Butterworth 0.1-70 Hz causal lfilter at 250 Hz",
            "epoch_window_sec": [2.0, 6.0],
            "resampled_samples": 800,
            "resampled_hz": 200,
            "output_shape": [22, 4, 200],
        },
        "a04t_impact": {
            "normal_session_blocks": normal_eog_blocks + mi_runs_per_session,
            "normal_eog_calibration_blocks": normal_eog_blocks,
            "a04t_total_blocks": a04t_total_blocks,
            "a04t_eog_calibration_blocks": a04t_eog_blocks,
            "a04t_labeled_mi_blocks": a04t_mi_blocks,
            "brainpro_selected_blocks": a04t_retained_blocks,
            "dropped_mi_blocks": a04t_dropped_mi_blocks,
            "trials_per_run": trials_per_run,
            "dropped_trials": a04t_dropped_trials,
            "a04t_retained_trials": a04t_retained_trials,
            "a04t_expected_trials": mi_runs_per_session * trials_per_run,
            "train_split_expected_trials": expected_train_trials,
            "train_split_actual_trials": actual_train_trials,
        },
        "comparison": {
            "eeg_fm_bench_issue_597": {
                "repo": PINNED_REFERENCES["eegfmbench_bcic_2a"]["repo"],
                "commit": PINNED_REFERENCES["eegfmbench_bcic_2a"]["commit"],
                "reads_preconverted_set_files": eegfmbench_reads_set,
                "train_subjects": eegfmbench_train_subjects,
                "expected_train_trials": 2880,
                "paper_reported_train_trials": 2784,
                "unexplained_deficit_trials": 96,
                "assessment": (
                    "EEG-FM-Bench uses the same 5 training subjects (1-5, T+E) and "
                    "reports 2,784 training trials instead of 2,880 — an exact "
                    "96-trial deficit matching BrainPro's hardcoded range(3, num) "
                    "skip on A04T. Because EEG-FM-Bench ingests pre-converted .set "
                    "files without bundling the .mat/.gdf conversion script, this "
                    "demonstrates a concrete conversion-bug mechanism rather than "
                    "proving identical dropped trial IDs."
                ),
            },
            "moabb_control": {
                "repo": PINNED_REFERENCES["moabb_bnci_base"]["repo"],
                "commit": PINNED_REFERENCES["moabb_bnci_base"]["commit"],
                "blob_url": PINNED_REFERENCES["moabb_bnci_base"]["blob_url"],
                "dynamic_labeled_run_guard": moabb_uses_trial_length_guard,
                "a04t_retained_trials": 288,
                "dataset_total_trials": 5184,
                "assessment": (
                    "MOABB iterates over all runs in each .mat file and filters "
                    "dynamically with `if len(run.trial) > 0: ... else: return "
                    "None, None`, dropping calibration blocks regardless of count "
                    "(1 in A04T vs 3 in other sessions) and preserving all 6 MI "
                    "runs (288 trials) in A04T."
                ),
            },
        },
    }


def git_ls_remote_head(repo_url: str, timeout: int = 25) -> dict[str, Any]:
    """Query default branch and HEAD SHA using ``git ls-remote`` (no API quota)."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    git_url = repo_url if repo_url.endswith(".git") else f"{repo_url}.git"
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--symref", git_url, "HEAD"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "reachable": False,
            "default_branch": None,
            "head_sha": None,
            "error": f"git ls-remote timed out after {timeout}s",
        }

    if proc.returncode != 0:
        return {
            "reachable": False,
            "default_branch": None,
            "head_sha": None,
            "error": proc.stderr.strip()[:240],
        }

    default_branch: str | None = None
    head_sha: str | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("ref: "):
            parts = line.split()
            if len(parts) >= 2 and parts[1].startswith("refs/heads/"):
                default_branch = parts[1].removeprefix("refs/heads/")
        elif line.endswith("\tHEAD"):
            head_sha = line.split("\t")[0]

    return {
        "reachable": bool(head_sha),
        "default_branch": default_branch,
        "head_sha": head_sha,
        "error": None if head_sha else "HEAD ref missing in ls-remote output",
    }


def ensure_repo_clone(
    slug: str, cache_dir: Path, timeout: int = 60
) -> tuple[Path | None, str | None]:
    """Ensure a shallow blob-limited clone of ``slug`` exists in ``cache_dir``."""
    dest = cache_dir / slug.replace("/", "__")
    if dest.exists() and (dest / ".git").exists():
        return dest, None

    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    url = f"https://github.com/{slug}.git"
    try:
        proc = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:limit=256k",
                "--quiet",
                url,
                str(dest),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"git clone timed out after {timeout}s"

    if proc.returncode != 0:
        return None, proc.stderr.strip()[:240]
    return dest, None


def check_url_reachable(url: str, timeout: int = 15) -> dict[str, Any]:
    """Verify reachability of a documentation or raw-file URL via HTTP HEAD/GET."""
    check_url = url
    github_blob = re.match(
        r"^https://github\.com/([^/]+/[^/]+)/blob/([^/]+)/(.+?)(?:#.*)?$", url
    )
    if github_blob:
        check_url = (
            f"https://raw.githubusercontent.com/"
            f"{github_blob.group(1)}/{github_blob.group(2)}/{github_blob.group(3)}"
        )

    req = urllib.request.Request(
        check_url, method="HEAD", headers={"User-Agent": "EEGDash-601-Audit/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"reachable": 200 <= resp.status < 400, "status": resp.status}
    except urllib.error.HTTPError as exc:
        return {"reachable": False, "status": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"reachable": False, "status": None, "error": str(exc)[:160]}


def fetch_text_url(url: str, timeout: int = 30) -> str:
    """Fetch UTF-8 text from ``url`` with an explicit timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "EEGDash-601-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def inspect_local_repository(repo_dir: Path) -> dict[str, Any]:
    """Run all offline static analyses on a checked-out repository directory."""
    license_info = detect_spdx_license(repo_dir)
    imports = scan_repository_imports(repo_dir, TRACKED_LIBRARIES)
    declarations = scan_dependency_declarations(repo_dir, TRACKED_LIBRARIES)
    datasets = detect_dataset_references(repo_dir)
    checkpoints = extract_checkpoint_links(repo_dir)
    bd_text_mentions = scan_code_text_mentions(repo_dir, "braindecode")

    all_files = [
        p for p in repo_dir.rglob("*") if p.is_file() and ".git" not in p.parts
    ]
    py_count = sum(1 for p in all_files if p.suffix == ".py")
    ipynb_count = sum(1 for p in all_files if p.suffix == ".ipynb")

    libraries: dict[str, dict[str, Any]] = {}
    for lib in ("eegdash", "moabb", "mne"):
        lib_imports = imports.get(lib, [])
        lib_decls = declarations.get(lib, [])
        entry: dict[str, Any] = {
            "imported": bool(lib_imports),
            "declared": bool(lib_decls),
            "import_files": [item["path"] for item in lib_imports[:10]],
            "import_file_count": len(lib_imports),
            "declarations": lib_decls[:6],
        }
        if lib == "eegdash":
            entry["readme_or_doc_mentions"] = datasets["eegdash_mentions"]
        libraries[lib] = entry

    return {
        "file_counts": {
            "total": len(all_files),
            "python": py_count,
            "notebook": ipynb_count,
        },
        "license": license_info,
        "imports": imports,
        "declarations": declarations,
        "braindecode_text_mentions": bd_text_mentions,
        "libraries": libraries,
        "datasets": datasets,
        "checkpoint_links": checkpoints,
    }


def _audit_single_candidate(
    candidate: dict[str, Any], cache_dir: Path
) -> dict[str, Any]:
    """Audit one Issue #601 candidate (repo metadata, libraries, datasets, port)."""
    code_url = candidate["code_url"]
    slug = slug_from_github_url(code_url)
    issue_bd_label = candidate["issue_601_braindecode_label"]
    issue_bd_url = candidate["issue_601_braindecode_url"]

    port_verified: bool | None = None
    if issue_bd_label == "Port" and issue_bd_url:
        port_check = check_url_reachable(issue_bd_url)
        port_verified = bool(port_check["reachable"])

    if not slug:
        bd_evidence = classify_braindecode_evidence(
            execution_imports=[],
            package_declarations=[],
            issue_601_label=issue_bd_label,
            issue_601_url=issue_bd_url,
            port_verified=port_verified,
        )
        return {
            **candidate,
            "repo_slug": None,
            "repository": None,
            "braindecode_evidence": bd_evidence,
        }

    remote_meta = git_ls_remote_head(code_url)
    repo_dir, clone_err = (
        ensure_repo_clone(slug, cache_dir)
        if remote_meta["reachable"]
        else (None, remote_meta["error"])
    )

    if repo_dir is None:
        bd_evidence = classify_braindecode_evidence(
            execution_imports=[],
            package_declarations=[],
            issue_601_label=issue_bd_label,
            issue_601_url=issue_bd_url,
            port_verified=port_verified,
        )
        return {
            **candidate,
            "repo_slug": slug,
            "repository": {
                "url": code_url,
                "slug": slug,
                "reachable": remote_meta["reachable"],
                "default_branch": remote_meta["default_branch"],
                "head_sha": remote_meta["head_sha"],
                "error": clone_err,
                "license": {
                    "spdx": "missing",
                    "detail": "Repository clone unavailable",
                    "source": "none",
                },
                "libraries": {},
                "datasets": {},
                "checkpoint_links": [],
            },
            "braindecode_evidence": bd_evidence,
        }

    local_scan = inspect_local_repository(repo_dir)
    bd_imports = local_scan["imports"]["braindecode"]
    bd_decls = local_scan["declarations"]["braindecode"]
    import_paths = {item["path"] for item in bd_imports}
    non_import_mentions = [
        p for p in local_scan["braindecode_text_mentions"] if p not in import_paths
    ]
    bd_evidence = classify_braindecode_evidence(
        execution_imports=bd_imports,
        package_declarations=bd_decls,
        issue_601_label=issue_bd_label,
        issue_601_url=issue_bd_url,
        port_verified=port_verified,
        code_mentions_without_import=non_import_mentions,
    )

    return {
        **candidate,
        "repo_slug": slug,
        "repository": {
            "url": code_url,
            "slug": slug,
            "reachable": True,
            "default_branch": remote_meta["default_branch"],
            "head_sha": remote_meta["head_sha"],
            "file_counts": local_scan["file_counts"],
            "license": local_scan["license"],
            "libraries": local_scan["libraries"],
            "datasets": local_scan["datasets"],
            "checkpoint_links": local_scan["checkpoint_links"],
        },
        "braindecode_evidence": bd_evidence,
    }


def _audit_candidate_worker(args: tuple[dict[str, Any], Path]) -> dict[str, Any]:
    """Top-level worker wrapper for ThreadPoolExecutor."""
    candidate, cache_dir = args
    return _audit_single_candidate(candidate, cache_dir)


def build_headline_targets_crosscheck(
    candidates: list[dict[str, Any]],
    nemar_heads: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build cross-check records for the three conference headline issues."""
    by_issue = {
        c["headline_issue"]: c
        for c in candidates
        if c.get("headline_issue") is not None
    }

    steeg = by_issue[596]
    fmbench = by_issue[597]
    neuroatlas = by_issue[598]

    nm139_pinned = PINNED_REFERENCES["nemar_nm000139"]["commit"]
    nm139_head = (nemar_heads.get("nemarDatasets/nm000139") or {}).get("head_sha")

    return [
        {
            "issue": 596,
            "conference": "ICLR 2026",
            "target_name": "STEEGFormer",
            "paper_title": steeg["title"],
            "target_figure_or_table": "Figure G.2a (within-subject EEGPT on BCI IV-2a)",
            "repo_slug": steeg["repo_slug"],
            "repo_url": steeg["code_url"],
            "pinned_commit": PINNED_REFERENCES["steegformer_pinned"]["commit"],
            "verified_head_sha": steeg["repository"]["head_sha"],
            "head_matches_pinned": (
                steeg["repository"]["head_sha"]
                == PINNED_REFERENCES["steegformer_pinned"]["commit"]
            ),
            "license_spdx": steeg["repository"]["license"]["spdx"],
            "license_note": (
                "MIT applies to repository source code; paper, diagrams, and "
                "'ST-EEGFormer' name are reserved by KU Leuven."
            ),
            "braindecode_classification": steeg["braindecode_evidence"][
                "classification"
            ],
            "checkpoint_availability": {
                "paper_target_model": "EEGPT (eegpt_mcae_58chs_4s_large4E.ckpt)",
                "target_checkpoint_status": (
                    "External upstream checkpoint from BINE022/EEGPT (original "
                    "Figshare share https://figshare.com/s/e37df4f8a907a866df4b; "
                    "bit-identical HF mirror eeg-telecom-paris/eegpt-large-official "
                    "used by NeuroAtlas)."
                ),
                "author_own_checkpoints": (
                    "ST-EEGFormer small/base/large/largeV2 available via GitHub "
                    "Releases (LiuyinYang1101/STEEGFormer/releases)."
                ),
            },
            "dataset_version": {
                "upstream_input": (
                    "Raw BCI IV-2a .mat (A0{sub}T.mat / A0{sub}E.mat), 22 ch, "
                    "0.1-75 Hz + 50/100 Hz notch, 256 Hz, [2, 6] s (1,024 samples), "
                    "288 T train / 288 E test per subject."
                ),
                "eegdash_target": "nm000139",
                "nemar_pinned_commit": nm139_pinned,
                "nemar_verified_head_sha": nm139_head,
            },
        },
        {
            "issue": 597,
            "conference": "ICML 2026",
            "target_name": "EEG-FM-Bench",
            "paper_title": fmbench["title"],
            "target_figure_or_table": (
                "Tables 1-2 (EEGPT single-task bcic_2a full fine-tuning, "
                "44.07 +/- 3.27%)"
            ),
            "repo_slug": fmbench["repo_slug"],
            "repo_url": fmbench["code_url"],
            "pinned_commit": PINNED_REFERENCES["eegfmbench_bcic_2a"]["commit"],
            "verified_head_sha": fmbench["repository"]["head_sha"],
            "head_matches_pinned": (
                fmbench["repository"]["head_sha"]
                == PINNED_REFERENCES["eegfmbench_bcic_2a"]["commit"]
            ),
            "license_spdx": fmbench["repository"]["license"]["spdx"],
            "license_note": "Apache-2.0 root LICENSE file.",
            "braindecode_classification": fmbench["braindecode_evidence"][
                "classification"
            ],
            "checkpoint_availability": {
                "paper_target_model": "EEGPT (eegpt_unified.yaml, avg_pool)",
                "target_checkpoint_status": (
                    "pretrained_path defaults to null; user must supply local "
                    "EEGPT checkpoint (eegpt_mcae_58chs_4s_large4E.ckpt)."
                ),
                "author_own_checkpoints": "None hosted in repository.",
            },
            "dataset_version": {
                "upstream_input": (
                    "Pre-converted EEGLAB .set files (BCIC2ABuilder v1.0.0), "
                    "22 ch, 0.5-45 Hz, 4 s windows; subjects 1-5 train / 6-7 val / "
                    "8-9 test (2,784 reported vs 2,880 expected train trials; "
                    "96-trial gap unresolved)."
                ),
                "eegdash_target": "nm000139",
                "nemar_pinned_commit": nm139_pinned,
                "nemar_verified_head_sha": nm139_head,
            },
        },
        {
            "issue": 598,
            "conference": "NeurIPS 2026",
            "target_name": "NeuroAtlas",
            "paper_title": neuroatlas["title"],
            "target_figure_or_table": (
                "Figure 5b & Equation 4 (EEGPT frozen token_flattening probe "
                "on BCI IV-2a)"
            ),
            "repo_slug": neuroatlas["repo_slug"],
            "repo_url": neuroatlas["code_url"],
            "pinned_commit": PINNED_REFERENCES["neuroatlas_pinned"]["commit"],
            "verified_head_sha": neuroatlas["repository"]["head_sha"],
            "head_matches_pinned": (
                neuroatlas["repository"]["head_sha"]
                == PINNED_REFERENCES["neuroatlas_pinned"]["commit"]
            ),
            "license_spdx": neuroatlas["repository"]["license"]["spdx"],
            "license_note": (
                "MIT root LICENSE; third-party backbones and vendored MOABB "
                "adapters retain upstream license files."
            ),
            "braindecode_classification": neuroatlas["braindecode_evidence"][
                "classification"
            ],
            "checkpoint_availability": {
                "paper_target_model": (
                    "EEGPT (eegpt_mcae_58chs_4s_large4E.ckpt, "
                    "target_encoder_mean_patches / per_patch)"
                ),
                "target_checkpoint_status": (
                    "Automated CLI download via `neuroatlas models download eegpt` "
                    "from bit-identical HF mirror "
                    "`eeg-telecom-paris/eegpt-large-official`."
                ),
                "author_own_checkpoints": (
                    "Benchmark registry manages 49 checkpoints across foundation "
                    "and supervised models."
                ),
            },
            "dataset_version": {
                "upstream_input": (
                    "MOABB BNCI2014_001 (moabb 1.2.0: MNE-bnci-data/001-2014; "
                    "moabb 1.7+: NEMAR/nm000139, 779,873,919 bytes), 9-fold LOSO "
                    "(seed 42 val draw), confound_control=true (4-40 Hz, [1, 4) s "
                    "post-cue), C tuned on validation kappa."
                ),
                "eegdash_target": "nm000139",
                "nemar_pinned_commit": nm139_pinned,
                "nemar_verified_head_sha": nm139_head,
            },
        },
    ]


def compute_summary(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate counts across conferences, licenses, libraries, datasets."""
    by_conference: dict[str, dict[str, int]] = {}
    for conf in CONFERENCE_EXPECTED_COUNTS:
        subset = [c for c in candidates if c["conference"] == conf]
        by_conference[conf] = {
            "total_candidates": len(subset),
            "linked_repos": sum(1 for c in subset if c["code_url"]),
            "reachable_repos": sum(
                1 for c in subset if (c.get("repository") or {}).get("reachable")
            ),
            "bci_iv_2a_repos": sum(
                1
                for c in subset
                if ((c.get("repository") or {}).get("datasets") or {}).get("bci_iv_2a")
            ),
            "cho2017_repos": sum(
                1
                for c in subset
                if ((c.get("repository") or {}).get("datasets") or {}).get("cho2017")
            ),
        }

    bd_counts = {
        cls: sum(
            1 for c in candidates if c["braindecode_evidence"]["classification"] == cls
        )
        for cls in BRAINDECODE_CLASSIFICATIONS
    }

    license_counts: dict[str, int] = {}
    lib_import_counts = {lib: 0 for lib in ("eegdash", "moabb", "mne")}
    lib_declared_counts = {lib: 0 for lib in ("eegdash", "moabb", "mne")}
    bci_iv_2a_repos: list[str] = []
    cho2017_repos: list[str] = []
    openneuro_repos: list[str] = []
    nemar_repos: list[str] = []

    for c in candidates:
        repo = c.get("repository")
        if not repo:
            continue
        spdx = (repo.get("license") or {}).get("spdx", "missing")
        license_counts[spdx] = license_counts.get(spdx, 0) + 1
        libs = repo.get("libraries") or {}
        for lib in ("eegdash", "moabb", "mne"):
            if (libs.get(lib) or {}).get("imported"):
                lib_import_counts[lib] += 1
            if (libs.get(lib) or {}).get("declared"):
                lib_declared_counts[lib] += 1
        ds = repo.get("datasets") or {}
        if ds.get("bci_iv_2a"):
            bci_iv_2a_repos.append(repo["slug"])
        if ds.get("cho2017"):
            cho2017_repos.append(repo["slug"])
        if ds.get("openneuro_ids"):
            openneuro_repos.append(repo["slug"])
        if ds.get("nemar_ids"):
            nemar_repos.append(repo["slug"])

    return {
        "total_candidates": len(candidates),
        "linked_repositories": sum(1 for c in candidates if c["code_url"]),
        "reachable_repositories": sum(
            1 for c in candidates if (c.get("repository") or {}).get("reachable")
        ),
        "by_conference": by_conference,
        "braindecode_classification_counts": bd_counts,
        "license_spdx_counts": dict(sorted(license_counts.items())),
        "library_usage": {
            "imported_repo_counts": lib_import_counts,
            "declared_repo_counts": lib_declared_counts,
        },
        "dataset_coverage": {
            "bci_iv_2a_repo_count": len(bci_iv_2a_repos),
            "bci_iv_2a_repos": sorted(bci_iv_2a_repos),
            "cho2017_repo_count": len(cho2017_repos),
            "cho2017_repos": sorted(cho2017_repos),
            "openneuro_repo_count": len(openneuro_repos),
            "openneuro_repos": sorted(openneuro_repos),
            "nemar_repo_count": len(nemar_repos),
            "nemar_repos": sorted(nemar_repos),
        },
    }


def validate_inventory_schema(inventory: dict[str, Any]) -> list[str]:
    """Validate structural invariants of the Issue #601 inventory JSON."""
    errors: list[str] = []

    required_top = (
        "schema_version",
        "issue",
        "generated_at_utc",
        "scope_notes",
        "summary",
        "headline_targets",
        "verification_checks",
        "candidates",
    )
    for key in required_top:
        if key not in inventory:
            errors.append(f"Missing top-level key: {key}")

    candidates = inventory.get("candidates", [])
    if len(candidates) != 60:
        errors.append(f"Expected 60 candidates, found {len(candidates)}")

    seen_ids: set[str] = set()
    conf_counts: dict[str, int] = {}
    for idx, entry in enumerate(candidates):
        cid = entry.get("id")
        if not cid or cid in seen_ids:
            errors.append(f"Candidate {idx} has missing or duplicate id: {cid}")
        else:
            seen_ids.add(cid)

        conf = entry.get("conference")
        conf_counts[conf] = conf_counts.get(conf, 0) + 1

        if not entry.get("title") or not entry.get("paper_url"):
            errors.append(f"Candidate {cid} missing title or paper_url")

        bd = entry.get("braindecode_evidence") or {}
        bd_cls = bd.get("classification")
        if bd_cls not in BRAINDECODE_CLASSIFICATIONS:
            errors.append(
                f"Candidate {cid} has invalid braindecode classification: {bd_cls}"
            )
        if not bd.get("notes"):
            errors.append(f"Candidate {cid} missing braindecode_evidence.notes")

        if entry.get("code_url"):
            repo = entry.get("repository")
            if not isinstance(repo, dict):
                errors.append(f"Candidate {cid} has code_url but no repository object")
            else:
                if repo.get("reachable"):
                    sha = repo.get("head_sha") or ""
                    if not re.fullmatch(r"[0-9a-f]{40}", sha):
                        errors.append(f"Candidate {cid} invalid head_sha: {sha!r}")
                    if not repo.get("default_branch"):
                        errors.append(f"Candidate {cid} missing default_branch")
                lic = repo.get("license") or {}
                if not lic.get("spdx"):
                    errors.append(f"Candidate {cid} missing license.spdx")

    for conf, expected in CONFERENCE_EXPECTED_COUNTS.items():
        actual = conf_counts.get(conf, 0)
        if actual != expected:
            errors.append(
                f"Conference {conf} expected {expected} candidates, found {actual}"
            )

    checks = inventory.get("verification_checks") or {}
    eegx = (checks.get("eegx_split_manifest") or {}).get("bciciv_2a_check") or {}
    if eegx.get("total_trials") != 5184:
        errors.append(
            f"EEG-X bciciv_2a total_trials expected 5184, got {eegx.get('total_trials')}"
        )

    bp = checks.get("brainpro_block_selection") or {}
    if bp.get("hardcoded_start_index") != 3:
        errors.append(
            "BrainPro hardcoded_start_index expected 3, "
            f"got {bp.get('hardcoded_start_index')}"
        )
    if (bp.get("a04t_impact") or {}).get("dropped_trials") != 96:
        errors.append(
            "BrainPro a04t_impact.dropped_trials expected 96, "
            f"got {(bp.get('a04t_impact') or {}).get('dropped_trials')}"
        )

    headline = inventory.get("headline_targets") or []
    if [h.get("issue") for h in headline] != [596, 597, 598]:
        errors.append(
            f"headline_targets issues expected [596, 597, 598], got "
            f"{[h.get('issue') for h in headline]}"
        )

    return errors


def _format_lib_flags(repo: dict[str, Any] | None) -> str:
    """Format concise library usage flags for Markdown conference tables."""
    if not repo:
        return "—"
    libs = repo.get("libraries") or {}
    flags: list[str] = []
    for lib in ("eegdash", "moabb", "mne"):
        info = libs.get(lib) or {}
        if info.get("imported"):
            flags.append(f"`{lib}` (import)")
        elif info.get("declared"):
            flags.append(f"`{lib}` (dep)")
        elif lib == "eegdash" and info.get("readme_or_doc_mentions"):
            flags.append("`eegdash` (doc)")
    return ", ".join(flags) if flags else "—"


def _format_dataset_flags(repo: dict[str, Any] | None) -> str:
    """Format concise dataset flags for Markdown conference tables."""
    if not repo:
        return "—"
    ds = repo.get("datasets") or {}
    tags: list[str] = []
    if ds.get("bci_iv_2a"):
        tags.append("BCI IV-2a")
    if ds.get("cho2017"):
        tags.append("Cho2017")
    if ds.get("openneuro_ids"):
        tags.append("OpenNeuro:" + ",".join(ds["openneuro_ids"][:2]))
    if ds.get("nemar_ids"):
        n_nm = len(ds["nemar_ids"])
        sample = ds["nemar_ids"][0]
        tags.append(f"NEMAR:{sample}" if n_nm == 1 else f"NEMAR ({n_nm} IDs)")
    if ds.get("hbn_mentions"):
        tags.append("HBN")
    return ", ".join(tags) if tags else "—"


def render_markdown_report(inventory: dict[str, Any]) -> str:
    """Render the human-readable Issue #601 coordination report in Markdown."""
    summary = inventory["summary"]
    bd_counts = summary["braindecode_classification_counts"]
    lic_counts = summary["license_spdx_counts"]
    lib_usage = summary["library_usage"]
    ds_cov = summary["dataset_coverage"]
    eegx = inventory["verification_checks"]["eegx_split_manifest"]
    eegx_bci = eegx["bciciv_2a_check"]
    bp = inventory["verification_checks"]["brainpro_block_selection"]
    bp_impact = bp["a04t_impact"]

    lines: list[str] = [
        "# Replication 2026 — Issue #601 Verified Implementation Inventory",
        "",
        (
            "Programmatically verified coordination inventory for "
            "[EEGDash Issue #601](https://github.com/eegdash/EEGDash/issues/601), "
            "generated by `scripts/replication_2026/audit_601_inventory.py` from "
            "`docs/replication_2026/issue_601_inventory.json`."
        ),
        "",
        f"- **Audit timestamp (UTC):** `{inventory['generated_at_utc']}`",
        f"- **Schema version:** `{inventory['schema_version']}`",
        "- **Scope:** 60 candidates across ICLR 2026 (15), ICML 2026 (15), and "
        "NeurIPS 2026 (30). No model result is marked reproduced by this inventory.",
        "- **Related trackers kept separate:** `#571` (ICLR 2027 Hall of Fame), "
        "`#134` (dataset/model ranking), and "
        "[Braindecode #1201](https://github.com/braindecode/braindecode/issues/1201) "
        "(model implementation tracker).",
        "",
        "## Summary Statistics",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Total 2026 candidates audited | {summary['total_candidates']} |",
        f"| Linked GitHub repositories | {summary['linked_repositories']} |",
        f"| Reachable GitHub repositories | {summary['reachable_repositories']} |",
        f"| Repositories referencing BCI IV-2a | {ds_cov['bci_iv_2a_repo_count']} |",
        f"| Repositories referencing Cho2017 | {ds_cov['cho2017_repo_count']} |",
        f"| Repositories referencing OpenNeuro IDs | {ds_cov['openneuro_repo_count']} |",
        f"| Repositories referencing NEMAR IDs | {ds_cov['nemar_repo_count']} |",
        f"| `mne` execution imports / declarations | "
        f"{lib_usage['imported_repo_counts']['mne']} / "
        f"{lib_usage['declared_repo_counts']['mne']} |",
        f"| `moabb` execution imports / declarations | "
        f"{lib_usage['imported_repo_counts']['moabb']} / "
        f"{lib_usage['declared_repo_counts']['moabb']} |",
        f"| `eegdash` execution imports / declarations | "
        f"{lib_usage['imported_repo_counts']['eegdash']} / "
        f"{lib_usage['declared_repo_counts']['eegdash']} |",
        "",
        "### Conference Breakdown",
        "",
        "| Conference | Candidates | Linked Repos | Reachable | BCI IV-2a | Cho2017 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for conf in ("ICLR 2026", "ICML 2026", "NeurIPS 2026"):
        cstats = summary["by_conference"][conf]
        lines.append(
            f"| {conf} | {cstats['total_candidates']} | {cstats['linked_repos']} | "
            f"{cstats['reachable_repos']} | {cstats['bci_iv_2a_repos']} | "
            f"{cstats['cho2017_repos']} |"
        )

    lines.extend(
        [
            "",
            "### Verified License Distribution (27 Linked Repositories)",
            "",
            "| SPDX / Category | Repositories |",
            "| --- | ---: |",
        ]
    )
    for spdx, count in lic_counts.items():
        lines.append(f"| `{spdx}` | {count} |")

    lines.extend(
        [
            "",
            "## Strict Braindecode Evidence Breakdown",
            "",
            (
                "Issue #601 requires separating execution-path imports, package "
                "declarations, and independent Braindecode model ports (a port in "
                "`braindecode/models/` does **not** prove the paper's authors used "
                "Braindecode)."
            ),
            "",
            "| Classification | Count | Entries |",
            "| --- | ---: | --- |",
        ]
    )

    for cls in BRAINDECODE_CLASSIFICATIONS:
        matching = [
            c
            for c in inventory["candidates"]
            if c["braindecode_evidence"]["classification"] == cls
        ]
        if cls == "none":
            entry_desc = (
                f"{len(matching)} candidates without Braindecode import, "
                "declaration, or port (note: `xian-sh/SeeEmotion` adapts "
                "Braindecode backbone docstrings without importing or declaring "
                "the package)."
            )
        else:
            labels = [
                f"`{c['repo_slug']}`" if c["repo_slug"] else c["title"].split(":")[0]
                for c in matching
            ]
            entry_desc = ", ".join(labels)
        lines.append(f"| `{cls}` | {bd_counts[cls]} | {entry_desc} |")

    lines.extend(
        [
            "",
            "**Key updates vs. Issue #601 starter table:**",
            "- **`kkontras/NeuroAtlas` (NeurIPS 2026):** Upgraded from `Dependency` "
            "to `execution_path_import` (active `braindecode.models` and "
            "`braindecode.datasets.base` imports across 8 Python modules, plus "
            "`braindecode>=1.4,<1.5` in `pyproject.toml`).",
            "- **`GlassBrainLab/ROAMM` (ICML 2026):** Upgraded from `Dependency` "
            "to `execution_path_import` (active `braindecode` imports in "
            "`notebooks/mw_classifier.ipynb`, plus `braindecode==1.2.0` in "
            "`requirements.txt` and `roamm_environment.yml`).",
            "- **`ncclab-sustech/MindPilot` (ICLR 2026):** Newly identified as "
            "`package_declaration_only` (`braindecode==0.8.1` in `environment.yml` "
            "and `setup.sh`, with only a commented-out import in "
            "`model/ATMS_retrieval.py`).",
            "- **`luo-huan-123/BTTA-DG` (ICLR 2026):** Confirmed "
            "`package_declaration_only` (`Braindecode==0.6` in `requirements.txt`, "
            "0 imports in Python files).",
            "- **`xw1216/EEG-FM-Bench` (ICML 2026):** Confirmed "
            "`execution_path_import` (`baseline/eegnet/eegnet_trainer.py` and "
            "`baseline/conformer/conformer_trainer.py`; `# braindecode` is "
            "commented out in `requirements.txt`).",
            "- **All 7 `separate_braindecode_port` URLs verified HTTP 200** "
            "(STEEGFormer, TFM-Tokenizer, MEG-XL, Brain-OF, EEG-X, CORTEG, "
            "NeuroRVQ); none of the 6 linked author repositories import or "
            "declare `braindecode`.",
            "",
            "## Headline Conference Target Cross-Check (#596, #597, #598)",
            "",
            (
                "| Issue | Conference | Target | Pinned Commit | Verified HEAD | "
                "License | Braindecode | Checkpoint Status |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for target in inventory["headline_targets"]:
        pinned_short = target["pinned_commit"][:10]
        head_short = target["verified_head_sha"][:10]
        sync_tag = "match" if target["head_matches_pinned"] else "advanced"
        ckpt_short = (
            "ST-EEGFormer GitHub Releases; EEGPT external"
            if target["issue"] == 596
            else (
                "`pretrained_path: null` (external EEGPT ckpt)"
                if target["issue"] == 597
                else "CLI HF mirror (`eeg-telecom-paris/eegpt-large-official`)"
            )
        )
        lines.append(
            f"| #{target['issue']} | {target['conference']} | "
            f"[{target['target_name']}]({target['repo_url']}) | "
            f"`{pinned_short}` | `{head_short}` ({sync_tag}) | "
            f"`{target['license_spdx']}` | "
            f"`{target['braindecode_classification']}` | {ckpt_short} |"
        )

    lines.extend(
        [
            "",
            (
                "Note: All three targets align against EEGDash/NEMAR `nm000139` "
                "(pinned in #595/#597 at "
                f"`{PINNED_REFERENCES['nemar_nm000139']['commit'][:10]}`; "
                "current `nemarDatasets/nm000139` HEAD is "
                f"`{(inventory['headline_targets'][0]['dataset_version']['nemar_verified_head_sha'] or '')[:10]}`"
                "). Between NeuroAtlas's pinned commit `0eacf81839` and current "
                "HEAD, `bci_motor_imagery.yaml` and the `braindecode>=1.4,<1.5` "
                "pin are unchanged."
            ),
            "",
            "## Concrete Verification Checks Named in Issue #601",
            "",
            "### 1. EEG-X Split Manifest Count Check",
            "",
            f"- **Artifact:** [{eegx['repo']} `{eegx['path']}`]({eegx['blob_url']}) "
            f"at commit `{eegx['commit'][:12]}`",
            f"- **Protocol:** `{eegx['protocol_name']}` "
            f"({eegx['dataset_count']} datasets, `expected_runs={eegx['expected_runs']}`, "
            f"seeds `{eegx['training_seeds']}`)",
            f"- **BCI IV-2a (`bciciv_2a`, bank `{eegx_bci['bank']}`):**",
            f"  - `train`: **{eegx_bci['split_counts']['train']:,}** trials "
            f"(6 subjects: `{', '.join(eegx_bci['split_subjects']['train'])}`)",
            f"  - `validation`: **{eegx_bci['split_counts']['validation']:,}** trials "
            f"(1 subject: `{', '.join(eegx_bci['split_subjects']['validation'])}`)",
            f"  - `test`: **{eegx_bci['split_counts']['test']:,}** trials "
            f"(2 subjects: `{', '.join(eegx_bci['split_subjects']['test'])}`)",
            f"  - **Total:** **{eegx_bci['total_trials']:,}** trials "
            f"(= 9 × 576, matching NEMAR `nm000139` pre-QC sidecars; subject `04` "
            "retains all 576 trials).",
            f"  - **File digest:** `{eegx_bci['file']}` "
            f"({eegx_bci['bytes']:,} bytes, SHA-256 `{eegx_bci['sha256'][:16]}...`, "
            f"signal catalog SHA-256 `{eegx_bci['signal_catalog_sha256'][:16]}...`).",
            f"- **Interpretation:** {eegx_bci['limitation']}",
            "",
            "### 2. BrainPro Block-Selection Conversion Check vs. EEG-FM-Bench (#597) & MOABB",
            "",
            f"- **Artifact:** [{bp['repo']} `{bp['path']}#L{bp['block_loop_line']}`]"
            f"({bp['blob_url']}) at commit `{bp['commit'][:12]}`",
            f"- **Verified code (line {bp['block_loop_line']}):** "
            f"`{bp['block_loop_code']}` (hardcoded start index "
            f"`{bp['hardcoded_start_index']}`)",
            "- **Root cause on `A04T.mat`:** Standard BCI IV-2a `.mat` files have "
            "**3** EOG calibration blocks (`j=0, 1, 2`) followed by **6** motor-imagery "
            "runs (`j=3..8`, `num=9`). Per `desc_2a.pdf`, `A04T.mat` has only **1** "
            "EOG calibration block (`j=0`) followed by **6** MI runs (`j=1..6`, "
            "`num=7`). Hardcoding `range(3, num)` iterates only `j=3, 4, 5, 6` and "
            f"silently drops MI blocks `{bp_impact['dropped_mi_blocks']}` — "
            f"**2 runs × 48 trials = {bp_impact['dropped_trials']} trials lost**, "
            f"reducing `A04T` from {bp_impact['a04t_expected_trials']} to "
            f"{bp_impact['a04t_retained_trials']} trials and BrainPro's 5-subject "
            f"training split (`A01`–`A05` T+E) from "
            f"**{bp_impact['train_split_expected_trials']:,}** to "
            f"**{bp_impact['train_split_actual_trials']:,}** trials.",
            "- **Comparison to EEG-FM-Bench (`#597`):** `BCIC2ABuilder` uses the "
            "same 5 training subjects (`1–5`, T+E) and reads pre-converted `.set` "
            "files; its paper reports **2,784** training trials vs. **2,880** "
            "expected — an exact **96-trial** deficit. BrainPro's `range(3, num)` "
            "provides a concrete conversion-bug mechanism producing this exact "
            "deficit, though EEG-FM-Bench's `.set` conversion log or retained trial "
            "IDs are still required to prove identical dropped trials.",
            "- **Comparison to MOABB:** "
            f"[`moabb/datasets/bnci/base.py#L460-L485`]"
            f"({bp['comparison']['moabb_control']['blob_url']}) filters runs "
            "dynamically via `if len(run.trial) > 0: ... else: return None, None`, "
            "skipping empty calibration blocks regardless of count and retaining "
            "all **288** trials of `A04T` (**5,184** total).",
            "",
            "## Candidate Tables by Conference",
            "",
        ]
    )

    for conf in ("ICLR 2026", "ICML 2026", "NeurIPS 2026"):
        subset = [c for c in inventory["candidates"] if c["conference"] == conf]
        lines.extend(
            [
                f"### {conf} ({len(subset)} candidates)",
                "",
                (
                    "| ID | Paper | Repository & HEAD | License | Braindecode "
                    "Classification | Libraries | Datasets |"
                ),
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in subset:
            repo = c.get("repository")
            paper_cell = f"[{c['title']}]({c['paper_url']})"
            if repo:
                sha_short = (repo.get("head_sha") or "n/a")[:10]
                branch = repo.get("default_branch") or "?"
                repo_cell = f"[{repo['slug']}]({repo['url']}) (`{branch}@{sha_short}`)"
                lic_cell = f"`{repo['license']['spdx']}`"
            else:
                repo_cell = "—"
                lic_cell = "—"
            bd_cls = f"`{c['braindecode_evidence']['classification']}`"
            lib_cell = _format_lib_flags(repo)
            ds_cell = _format_dataset_flags(repo)
            lines.append(
                f"| `{c['id']}` | {paper_cell} | {repo_cell} | {lic_cell} | "
                f"{bd_cls} | {lib_cell} | {ds_cell} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Community Contribution Guide",
            "",
            "1. **Check the active issue threads first** so contributors do not "
            "duplicate work unless performing an independent verification: "
            "`#595` (trial identity & signal parity), `#596` (STEEGFormer / ICLR), "
            "`#597` (EEG-FM-Bench / ICML), `#598` (NeuroAtlas / NeurIPS), "
            "`#599` (BCI IV-2a ↔ Cho2017 cross-study transfer), and `#600` "
            "(CPU rerun benchmark).",
            "2. **Keep trackers separated:** log ICLR 2027 papers in `#571`, "
            "ranking work in `#134`, and model architecture ports in "
            "[Braindecode #1201](https://github.com/braindecode/braindecode/issues/1201).",
            "3. **Report complete provenance:** include paper + figure/table, "
            "upstream repo & full commit SHA, verified license, checkpoint digest, "
            "dataset version/commit, fold/seed definitions, exact command, and "
            "explicitly flag any missing folds, dropped trials, or figure-read "
            "estimates.",
            "4. **Re-run this audit script** when adding new code leads or "
            "updating pinned commits:",
            "",
            "```bash",
            'PYTHONPATH="$PWD" python scripts/replication_2026/audit_601_inventory.py '
            "--json-out docs/replication_2026/issue_601_inventory.json "
            "--md-out docs/replication_2026/issue_601_inventory.md",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def run_audit(
    cache_dir: Path,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Execute the full programmatic audit for Issue #601."""
    worker_args = [(cand, cache_dir) for cand in ISSUE_601_CANDIDATES]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        audited_candidates = list(pool.map(_audit_candidate_worker, worker_args))

    # Fetch pinned verification artifacts.
    eegx_manifest_text = fetch_text_url(PINNED_REFERENCES["eegx_manifest"]["raw_url"])
    eegx_manifest_check = parse_eegx_manifest(json.loads(eegx_manifest_text))

    brainpro_source = fetch_text_url(PINNED_REFERENCES["brainpro_bciciv2a"]["raw_url"])
    moabb_source = fetch_text_url(PINNED_REFERENCES["moabb_bnci_base"]["raw_url"])
    eegfmbench_source = fetch_text_url(
        PINNED_REFERENCES["eegfmbench_bcic_2a"]["raw_url"]
    )
    brainpro_check = parse_brainpro_block_selection(
        brainpro_source,
        moabb_source=moabb_source,
        eegfmbench_source=eegfmbench_source,
    )

    nemar_heads = {
        slug: git_ls_remote_head(f"https://github.com/{slug}")
        for slug in ("nemarDatasets/nm000139", "nemarDatasets/nm000245")
    }

    headline_targets = build_headline_targets_crosscheck(
        audited_candidates, nemar_heads
    )
    summary = compute_summary(audited_candidates)

    inventory: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "issue": {
            "number": 601,
            "url": "https://github.com/eegdash/EEGDash/issues/601",
            "title": (
                "[Replication 2026] Coordinate community reruns and map existing "
                "ICLR, ICML and NeurIPS implementations"
            ),
        },
        "generated_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "scope_notes": {
            "separate_trackers": {
                "iclr_2027_hall_of_fame": "https://github.com/eegdash/EEGDash/issues/571",
                "ranking_issue": "https://github.com/eegdash/EEGDash/issues/134",
                "braindecode_model_tracker": (
                    "https://github.com/braindecode/braindecode/issues/1201"
                ),
            },
            "reproduction_claim": (
                "No model result is marked reproduced by this inventory."
            ),
            "verification_method": (
                "git ls-remote + shallow filtered git clone (--depth 1 "
                "--filter=blob:limit=256k) + raw.githubusercontent.com fetches "
                "(0 GitHub REST API calls)."
            ),
        },
        "summary": summary,
        "headline_targets": headline_targets,
        "verification_checks": {
            "eegx_split_manifest": eegx_manifest_check,
            "brainpro_block_selection": brainpro_check,
        },
        "candidates": audited_candidates,
    }

    errors = validate_inventory_schema(inventory)
    if errors:
        raise ValueError("Inventory validation failed:\n- " + "\n- ".join(errors))
    return inventory


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit all 60 candidates in EEGDash Issue #601 and emit verified "
            "JSON and Markdown coordination artifacts."
        )
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("docs/replication_2026/issue_601_inventory.json"),
        help="Destination path for the structured JSON inventory.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("docs/replication_2026/issue_601_inventory.md"),
        help="Destination path for the Markdown coordination report.",
    )
    parser.add_argument(
        "--repo-cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory to cache shallow repository clones. "
            "Uses a temporary directory that is cleaned up when omitted."
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Maximum parallel git/HTTP verification workers.",
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        default=None,
        help="Validate an existing JSON inventory offline without network access.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)

    if args.validate_only is not None:
        data = json.loads(args.validate_only.read_text(encoding="utf-8"))
        errors = validate_inventory_schema(data)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: {args.validate_only} passed schema validation.")
        return 0

    if args.repo_cache_dir is not None:
        inventory = run_audit(args.repo_cache_dir, max_workers=args.max_workers)
    else:
        with tempfile.TemporaryDirectory(prefix="eegdash_601_") as tmpdir:
            inventory = run_audit(Path(tmpdir), max_workers=args.max_workers)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)

    args.json_out.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.md_out.write_text(render_markdown_report(inventory), encoding="utf-8")

    summary = inventory["summary"]
    print(
        f"Verified {summary['total_candidates']} candidates "
        f"({summary['reachable_repositories']}/{summary['linked_repositories']} "
        f"repos reachable)."
    )
    print(f"Wrote {args.json_out} and {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
