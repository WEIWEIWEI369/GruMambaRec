# GruMambaRec

### Requirements

- Python 3.10.14
- PyTorch 2.1
- CUDA 11.8
- Install RecBole:
  - `pip install recbole`
- Install causal Conv1d and the core Mamba package:
  - `pip install causal-conv1d>=1.2.0`
  - `pip install mamba-ssm`

You can also refer to the required environment specifications in `environment.yaml`.

### Run

```
python run.py
```

Specifying the dataset in `config.yaml` will trigger an automatic download. Please set an appropriate maximum sequence length in `config.yaml` for each dataset before training.

### dataset

The Gowalla dataset is available for download in Recbole[https://github.com/RUCAIBox/RecSysDatasets]

## Acknowledgment

This project is based on [Mamba](https://github.com/state-spaces/mamba), [Causal-Conv1d](https://github.com/Dao-AILab/causal-conv1d), and [RecBole](https://github.com/RUCAIBox/RecBole). Thanks for their excellent works.