# SNNCuda EMNIST

Standalone EMNIST letters trainer/tester that consumes the local SNNCuda
library and loads the network structure from SONATA JSON.

## Layout

- `configs/emnist_letters.sonata.json` describes a 784 pixel input population,
  a 4096 neuron sparse feature population, a 26 neuron letter readout
  population, feature-to-letter readout synapses, and letter-to-feature
  feedback synapses. A direct pixel-to-letter projection is also kept for
  comparison with `--direct-pixels`.
- `src/main.cpp` loads EMNIST IDX files, trains supervised readout and feedback
  weights, and evaluates both the score readout and SNNCuda CUDA readout.

The default data path is:

```text
/home/dean/repos/SNNFrame/data/EMNIST
```

The default SNNCuda dependency path is:

```text
/home/dean/repos/SNNCuda
```

`--train-limit` and `--test-limit` are class-balanced when nonzero. A value of
`0` uses every valid sample in the split.

## Build

Requirements:

- CMake 3.22 or newer
- C++20 compiler
- CUDA-capable SNNCuda checkout for CUDA readout modes
- EMNIST letters IDX files under `/home/dean/repos/SNNFrame/data/EMNIST`,
  or pass a different directory with `--data-dir`

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If SNNCuda is somewhere else, configure with:

```bash
cmake -S . -B build -DSNNCUDA_SOURCE_DIR=/path/to/SNNCuda
```

## Run

```bash
./build/snncuda_emnist
```

Useful smaller run:

```bash
./build/snncuda_emnist --train-limit 2600 --test-limit 520 --spike-test-limit 130
```

CUDA feedforward evaluation uses SNNCuda's persistent inference session and
direct fixed-weight readout mode:

```bash
./build/snncuda_emnist --cuda --train-limit 0 --test-limit 0 --spike-test-limit 20800
```

CUDA recurrent feedforward evaluation uses the learned letter-to-feature
feedback projection for a small number of settling iterations. The defaults
are conservative and matched the direct feedforward accuracy in the last full
test run, but recurrent mode is slower than direct feedforward:

```bash
./build/snncuda_emnist --recurrent-feedforward --train-limit 0 --test-limit 0 --spike-test-limit 20800
```

Score-only full dataset run:

```bash
./build/snncuda_emnist --train-limit 0 --test-limit 0 --spike-test-limit 0
```

## Current Results

Full EMNIST letters runs use all 124,800 training samples and all 20,800 test
samples. The current hidden-feature network keeps 224 active pixels, expands
them into a 4096-neuron sparse feature population, and retains 256 active
features per image.

| Mode | Command | Accuracy | Correct | CUDA time |
| --- | --- | ---: | ---: | ---: |
| Score readout | `--spike-test-limit 0` | `0.587356` | `12217 / 20800` | n/a |
| CUDA feedforward | `--cuda --spike-test-limit 20800` | `0.587356` | `12217 / 20800` | `0.884582s` |
| CUDA recurrent feedforward | `--recurrent-feedforward --spike-test-limit 20800` | `0.587356` | `12217 / 20800` | `3.518311s` |

The recurrent feedforward path exercises learned letter-to-feature feedback
without reducing accuracy, but it is slower than direct fixed feedforward for
this prototype classifier.

Use `--help` for all options.
