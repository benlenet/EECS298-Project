# GRU spike-inference accelerator

A compact causal recurrent model turns each neuron's ΔF/F samples into a spike rate, trained in floating point and run as a fixed-point kernel on the KV260 that serves many neurons per imaging frame.

The presented design is the **SA-GRU** (Systolic Array GRU) in `kv260/`, which keeps its own terms in its README and design report. The terms below are those of the model-selection code in `train/`, `quant/` and `hls/`.

## Language

### Models

**Cell**:
The recurrent equations a model uses to update a neuron's hidden state each frame: GRU, MGU, Li-GRU, minGRU or MiRU-2.
_Avoid_: architecture, layer type

**RGRU**:
A GRU trained with its recurrent weights frozen at their random initial values. A training variant of the GRU, not a cell of its own.
_Avoid_: RGRU cell

**Cell settings**:
Values that fix a cell's equations apart from its trained parameters, such as Li-GRU's clip or MiRU's λ and β.
_Avoid_: hyperparameters

**Hidden size (H)**:
The width of each recurrent layer.
_Avoid_: using it to mean state size

**State size**:
Hidden-state words kept per neuron: the number of state layers times H. Equal to H for every cell except minGRU.
_Avoid_: hidden size

### Weights

**Weights file**:
A saved model, trained or random, holding everything needed to rebuild it: cell, hidden size, cell settings, output activation, input scale and every parameter.
_Avoid_: weights dict, npz, model

**Checkpoint**:
A snapshot of a model taken during training to keep the best epoch; never read outside training.
_Avoid_: model file

**Kernel weights**:
A model's parameters as one flat array of fixed-point words, in kernel order, as the hardware loads them.
_Avoid_: flat weights

**Kernel order**:
The sequence in which a cell's parameters appear in the kernel weights.
_Avoid_: load order
