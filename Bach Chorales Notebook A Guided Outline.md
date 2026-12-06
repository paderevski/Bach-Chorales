# Bach Chorales Notebook: A Guided Outline

Dec 3, 2026 · @Patrick White

## Overview

This notebook trains a recurrent network on Bach's four-part chorales, then uses it to compose new ones. It predicts music one chord at a time: given the last 64 time steps, the model guesses the next soprano, alto, tenor and bass notes, and that guess is fed back in to get the next chord.

The pipeline has four stages, matching the notebook's headings:

1. **Setup**: install the MIDI and audio libraries and import everything.
2. **Preprocess**: define the helper functions (loading, key detection, windowing, encoding, sampling, MIDI output, plotting). These cells only define functions; nothing runs yet.
3. **Load Data and Train**: read the chorales, build training windows, define the model and fit it.
4. **Test**: seed the model with the opening of a real chorale, generate new music, and save it as MIDI, WAV and a piano-roll plot.

The notebook is written for Colab and keeps everything on Google Drive. It reads chorale CSVs from `MyDrive/Colab/bach/train` and writes checkpoints and songs to other folders in `MyDrive/Colab`. Change those paths to match your Drive before running.

**How the data is represented.** Each chorale CSV has one row per sixteenth note and four columns (S, A, T, B). Each value is a MIDI note number, and 0 means rest. Keep this picture in mind; almost every function reshapes it in some way.

## Cell-by-cell walkthrough

Cells are listed in notebook order. Function names are given so you can find each one quickly.

### Setup

- **Install libraries.** Checks for `mido`. If it is missing, installs `mido` and `pretty_midi`, installs the FluidSynth synthesizer, and copies a General MIDI soundfont to `font.sf2` so MIDI can be rendered to audio.
- **Mount Drive.** Connects Google Drive so the notebook can read the data and save checkpoints and songs. Colab will ask you to authorize it.
- **Imports.** TensorFlow/Keras layers, NumPy, pandas, scikit-learn's `train_test_split`, `mido` and `pretty_midi` for MIDI, `librosa` and matplotlib for plots, and IPython's `Audio` and `display` for playback. Some imports are repeated; that is harmless.

### Preprocess (function definitions)

**MIDI output**

- `quartet_to_midi`: turns a (time steps × 4) SATB array into a MIDI file with one track per voice, using string instrument sounds. Each row is one sixteenth note. A voice that repeats the same pitch is held rather than re-struck, and 0 is a rest.
- `array_to_midi`: the same idea for a single melody line, played on piano. It is not used later.

**Key detection and transposition**

- `closest_major` and `closest_minor`: fold every note in a song into one of 12 pitch classes and make a histogram. They then compare it with a major or minor triad template (root, third, fifth) in each of the 12 keys. The key with the smallest L1 distance wins.
- `closest_key`: runs both and returns whichever of major or minor fits better. The goal is to transpose every chorale to C, so the model doesn't have to learn the same patterns in 12 keys.
- `insert_row_every_nth`: inserts a marker row every 16 steps (one bar), to add a sense of the beat. The call to it is commented out, so it is not used right now.

**Building the dataset**

- `load_files`: reads every CSV in the folder and transposes each one to C. It shifts by at most 6 semitones up or down so voices stay in range. Every chorale is then joined into one long sequence, with a `[0,0,0,0]` row between pieces. `np.append` flattens the data, so the result is a 1-D stream of S, A, T, B, S, A, T, B…. Last, it shifts all note numbers so the lowest real note is 1. This keeps the vocabulary small. It returns that shift (`global_shift`) so it can be undone later, and plots a histogram of note frequencies.
- `get_windows`: cuts the stream into training examples. Each input is 256 tokens, which is 64 time steps or four bars. Each target is the next 4 tokens, which is the next chord. The window slides by 4, one time step at a time.
- `one_hot_encode`: converts each target chord into four one-hot vectors, giving shape (examples, 4, number of notes).
- `get_zero_rows`: finds windows that begin with `[0,0,0,0]`, meaning windows that start right at the beginning of a chorale. These become seeds for generation.

**Generation**

- `sample_note`: picks one note from a probability distribution. It divides the log-probabilities by a temperature before sampling. A low temperature makes safer, more repetitive choices; a high temperature is more adventurous.
- `get_next`: produces one chord. It runs the encoder once on the window, then samples the voices in order: bass first, then soprano given that bass, alto given both, and tenor given all three. Each head receives the notes that were actually sampled, just as it received the true notes during training.
- `get_several`: calls `get_next` in a loop. Each new chord is appended to the output and also slides into the input window. After the requested number of chords, it keeps going until the same chord appears 3 times in a row, giving a held, cadence-like ending. It gives up after 64 extra chords if no held chord appears. Finally it reshapes the output into one row per time step and drops all-rest rows, such as the song separator at the start of the seed.

**Visualization**

- `display_piano_roll` and `plot_piano_roll`: draw a MIDI file as a piano roll, with time on the x-axis and pitch on the y-axis. Only `plot_piano_roll` is used.

### Load Data

- Calls `load_files`, `get_windows` (width 256) and `one_hot_encode` to produce `X` (integer note tokens) and `Y_one_hot` (targets).

### Train

- **Model definition.** Splits off 20% as a test set, then builds the model in two parts:
  - an **encoder** that reads the 256-token window: an `Embedding` that turns each note token into a 1000-dimensional vector, two stacked bidirectional GRU layers (256 units each, with dropout), then a 128-unit `Dense` layer and `LayerNormalization`;
  - four softmax **output heads**, one per voice, decided in the order bass, soprano, alto, tenor. Each head sees the encoder's features plus the actual notes of the voices before it: soprano gets the bass, alto gets bass and soprano, and tenor gets all three. This way the voices fit together instead of being guessed independently.

  The model therefore has four inputs: the window and the bass, soprano and alto notes as one-hot vectors. It compiles with Adam (learning rate 0.01) and one categorical cross-entropy loss per voice, all weighted equally.
- **First fit.** Splits the targets into four arrays, one per head. `model_inputs` builds the four inputs, taking the given notes from the *true* next chord. Training on the true earlier voices is called **teacher forcing**. The cell also sets up early stopping (patience 3) and a checkpoint callback that saves the best model to Drive, then runs a single warm-up epoch.
- **Main fit.** Trains up to 10 more epochs with batch size 512, early stopping and checkpointing.

### Evaluate

- Scores the trained model on the 20% test split, which it never saw during training. It prints loss and accuracy for each voice head: `outputS` is soprano, `outputA` alto, `outputT` tenor and `outputB` bass.

### Test

- Shows `global_shift`, the offset that was subtracted from all notes during loading.
- **Generate songs.** Makes 20 chorales. Each one starts from a random test window that begins a real piece and generates 96 chords (about six bars), plus the ending, at a random temperature near 0.7. Each result is shifted back to real MIDI pitches, saved as `.mid`, rendered to `.wav` with FluidSynth, plotted as a piano roll, and given an audio player. Songs are numbered, and running the cell again continues the numbering so earlier files are not overwritten.
- **Replay.** Re-plots and replays the most recent batch of songs without generating new ones.

## Things to notice and try

This is working research code. A few design choices are worth understanding before you build on it.

**Design notes**

- During training, each head is given the *true* earlier voices. During generation, it gets the voices the model just sampled. If an early voice is sampled badly, the later voices still try to fit it, which keeps the chord coherent but can carry a mistake forward.
- Validation during training comes from `validation_split=0.1`. The separate 20% test split is used for the Evaluate step and as a source of seeds.
- A few pieces are defined but unused: `array_to_midi`, `insert_row_every_nth`, `display_piano_roll`, and the `tempo` arguments. They are left in as starting points.

**Questions to think about**

- Why transpose everything to C? What would change if you didn't?
- A window of 256 tokens is 64 sixteenth notes. How much musical context is that, and is it enough to remember a phrase?
- Why predict bass first in the chain? Try another order and compare.
- What do you hear at temperature 0.3 versus 1.2?

**Ideas for extending it**

- Turn on `insert_row_every_nth` so the model sees bar lines, then compare rhythm and phrasing.
- Replace the GRUs with an LSTM or a small Transformer, or try a longer or shorter window.
- Change the order in which voices are decided, for example soprano first, and compare test accuracy and how the results sound.
- Compare per-voice test accuracy. Which voice is hardest to predict, and why might that be?
