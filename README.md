# Biofilm Morphology Prediction with ConvGRU

This repository contains the deep-learning code used for biofilm morphology prediction under stepwise flow loading. The current training implementation uses a ConvGRU-based encoder-decoder network that takes grayscale biofilm images together with flow information as input and predicts the subsequent biofilm morphology.

## What model is used?

Although both ConvGRU and ConvLSTM cells are defined in the codebase, the current `main.py` training script effectively selects the ConvGRU configuration by default. The repository therefore corresponds to a ConvGRU implementation for the manuscript results associated with this code snapshot.

## Repository structure

```text
.
├── ConvRNN.py
├── encoder.py
├── decoder.py
├── model.py
├── loaddataset.py
├── main.py
├── test.py
├── utils.py
├── earlystopping.py
├── requirements.txt
├── .gitignore
├── LICENSE
├── CITATION.cff
├── biofilm_deal/
│   ├── 1/   # train
│   ├── 2/   # valid
│   └── 3/   # test
└── docs/
    ├── data_description.md
    └── reproduction_guide.md
```

## Dataset organization

The dataset folder is `biofilm_deal/`, with three subfolders:

- `biofilm_deal/1`: training subset
- `biofilm_deal/2`: validation subset
- `biofilm_deal/3`: test subset

Image filenames follow the pattern:

```text
0(4).jpg
4(8).jpg
```

In the current loader:

- the number before `(` is used for sorting the temporal order;
- the number inside parentheses is parsed as the flow value.

## Input and output setting

The current default setting in the scripts is:

- `frames_input = 3`
- `frames_output = 1`
- `width = 432`
- `height = 180`

The model input is formed by concatenating:

1. the grayscale biofilm image sequence, and
2. the flow sequence expanded to the same spatial size.

## Installation

```bash
pip install -r requirements.txt
```

## Training

Run:

```bash
python main.py --convgru -frames_input 3 -frames_output 1 -width 432 -height 180 -epochs 200
```

If no model-type flag is provided, the current training script still falls back to ConvGRU.

## Testing and figure generation

Run:

```bash
python test.py --convgru -frames_input 3 -frames_output 1 -width 432 -height 180
```

The current `test.py` reads from `biofilm_deal/3` and saves prediction figures under the `images/` directory.

## Notes

- The code currently contains both active and legacy blocks in `loaddataset.py`. It is recommended to keep only the active version before a public release.
- The environment variable `CUDA_VISIBLE_DEVICES` is hard-coded in the current scripts. You may need to edit it for your local machine.
- Model checkpoints and processed datasets can be archived separately in a data repository for manuscript submission.
