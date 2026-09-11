NeoLM
=====

Projet expérimental de modèle de langage léger explorant des architectures non-Transformer.

### Table of Contents

- [Objectives](#objectives)
- [Philosophy](#philosophy)
- [Current Status](#current-status)
- [Goal](#goal)
- [Models History](#models-history)
- [Note](#-note)

## Objectives

NeoLM is an experimental project aiming to progressively build language models that can rival early Transformer-based models such as GPT-2, while remaining efficient and runnable on consumer hardware.

The project foloows an incremental research approach, where performance and architectural complexity are improved step by step.

The goal is to build models that :
- run on consumer GPUs (e.g RTX 3060/4060 and more class hardware)
- rely on recurrent and memory-based architectures with experimentation features instead of full self-attention
- progressively increase in capability throught iterative versions

## Pholisophy

NeoLM is not a final product, but an evolving experimentation framework.

Each version of the model introduces :
- new architectural ideas
- improved memory mechanisms
- better training stability
- higher language understanding capabilities

## Current Status

The project is in early experimental stages, focusing on :
- lightweight token processing
- basic language generation capabilities

## Goal

The long-term objective is to build a family of models that progressively approach the performance of early large-scale language models (such as GPT-2), while using significantly less computational resources.

## Models History

|Model|Status|Description|
|-|-|-|
| [NeoLM-v1](models/v1/README.md) | In Development | Basic recurrent memory architecture | 

## Repo structure
```
    
    └── 📁bpe
        └── __init__.py
        └── tokenizer.py
    └── 📁models
        └── 📁v1
            └── 📁saves
            └── model_v1.py
    └── README.md
```

## 🇫🇷 Note

This is a solo research project developed in France by an independent student exploring alternative AI architectures.