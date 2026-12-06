# Bach Chorales

A small recurrent network that learns Bach's four-part chorales and then composes new ones. It writes music one chord at a time. Given the last 64 time steps, the model predicts the next soprano, alto, tenor and bass notes. That chord is added to the music and fed back in to predict the next one.

The model is written in PyTorch. The same code comes in two forms:

| File | What it is |
|---|---|
| `Bach_Chorales_Torch.ipynb` | The notebook. Trains the model, then generates songs with piano-roll plots and audio players. |
| `Bach_Chorales_Torch.py` | The same code as a plain Python script, for running from the command line. It saves MIDI files only (see [Running the script](#running-the-script)). |
| `Bach_Chorales_Generator.ipynb` | The original TensorFlow/Keras version, kept for reference. |
| `fix_midis.py` | Utility that repairs MIDI files made by an older version of the code, where every voice played the wrong instrument, and re-renders their WAVs. |
| `bach/` | The chorale data: `train/` (229 chorales), `valid/` and `test/`. Only `train/` is used. `bach-csv.zip` is the same data, compressed. |

## How the data is represented

Each chorale is a CSV file with one row per sixteenth note and four columns: soprano, alto, tenor and bass (S, A, T, B). Each value is a MIDI note number, and 0 means a rest. Almost every function in the code reshapes this table in some way, so keep it in mind.

## Setup

1. **Python packages.** Install them into a virtual environment:

   ```bash
   python -m venv env
   source env/bin/activate
   pip install -r requirements.txt
   ```

   On Linux, `pip install torch` normally installs the CUDA build. Install it from [pytorch.org](https://pytorch.org/get-started/locally/) if you need a specific one.

2. **FluidSynth** turns MIDI into audio. Only the notebook uses it.

   ```bash
   brew install fluidsynth        # macOS
   sudo apt install fluidsynth    # Debian / Ubuntu
   ```

3. **A soundfont** named `font.sf2` in the project folder. Any General MIDI soundfont works. On Debian/Ubuntu, `apt install fluid-soundfont-gm` provides one; copy it with `cp /usr/share/sounds/sf2/FluidR3_GM.sf2 ./font.sf2`. Soundfonts are large, so `.sf2` files are not committed.

The code picks the fastest device it finds: a CUDA GPU, then an Apple Silicon GPU (`mps`), then the CPU. It prints which one it chose.

## Running the notebook

Open `Bach_Chorales_Torch.ipynb` and run the cells in order. The first cell installs FluidSynth with `apt`, so it only works on Debian/Ubuntu; elsewhere, skip it and install FluidSynth yourself.

Generated songs are saved to `generated_songs/` as `.mid` and `.wav` files. The notebook also shows a piano roll and an audio player for each one. The audio players store the sound inside the notebook, which can make the file hundreds of megabytes. Use **Clear All Outputs** before saving or committing it.

## Running the script

```bash
python Bach_Chorales_Torch.py
```

The script runs the whole pipeline: it loads the data, trains, scores the model on the test set, and writes 20 new chorales to `generated_songs/` as MIDI files. The steps that only make sense in a notebook are commented out: installing FluidSynth, rendering WAVs, plotting and audio playback.

To make WAVs from the script's MIDI files, run FluidSynth on each one. Put the options before the soundfont and MIDI file:

```bash
for f in generated_songs/chorale-*.mid; do
  fluidsynth -ni -F "${f%.mid}.wav" -r 44100 font.sf2 "$f"
done
```

The script and the notebook should stay the same. If you change one, make the same change in the other, or regenerate the script with `jupyter nbconvert --to script Bach_Chorales_Torch.ipynb`. That puts back the lines the script has commented out, so comment them out again.

## How the code works

The sections below follow the notebook's headings. Function names are given so you can find each one quickly.

### Setup

- **Install.** On Debian/Ubuntu, installs FluidSynth and copies a soundfont to `font.sf2`.
- **Imports and device.** Imports PyTorch, NumPy, pandas, scikit-learn's `train_test_split`, `mido` and `pretty_midi` for MIDI, `librosa` and matplotlib for plots, and `tqdm` for progress bars. Then chooses the device.

### Preprocess (function definitions)

These cells only define functions; nothing runs yet.

**MIDI output**

- `quartet_to_midi`: turns a (time steps × 4) SATB array into a MIDI file. Each voice gets its own track, channel and instrument: violin, viola, cello and contrabass. A voice that repeats the same pitch is held rather than re-struck, 0 is a rest, and the final chord is held a little longer.
- `array_to_midi`: the same idea for a single melody line, played on piano. It is not currently used.

**Key detection and transposition**

- `closest_major` and `closest_minor`: fold every note in a song into one of 12 pitch classes and make a histogram. They then compare it with a major or minor triad template (root, third, fifth) in each of the 12 keys. The key with the smallest distance wins.
- `closest_key`: runs both and returns whichever of major or minor fits better. Every chorale is transposed to C, so the model doesn't have to learn the same patterns in 12 keys.
- `insert_row_every_nth`: inserts a marker row every 16 steps (one bar), to give a sense of the beat. Its call is commented out, so it is not used.

**Building the dataset**

- `load_files`: reads every CSV in the folder and transposes each one to C. It moves each chorale at most 6 semitones up or down, so voices stay in range. All the chorales are then joined into one long stream, with a `[0,0,0,0]` row between pieces. `np.append` flattens the data, so the result is a 1-D stream: S, A, T, B, S, A, T, B…. Last, it shifts all note numbers so the lowest real note is 1, which keeps the vocabulary small. It returns that shift (`global_shift`) so it can be undone later.
- `get_windows`: cuts the stream into training examples. Each input is 256 tokens, which is 64 time steps or four bars. Each target is the next 4 tokens: the next chord. The window slides forward one time step (4 tokens) at a time.
- `get_zero_rows`: finds windows that begin with `[0,0,0,0]`, meaning windows that start at the beginning of a chorale. These become the seeds for generation.

**Visualization**

- `display_piano_roll` and `plot_piano_roll`: draw a MIDI file as a piano roll, with time across and pitch up the side. Only `plot_piano_roll` is used.

### Load Data

Calls `load_files` and `get_windows` to produce `X` (windows of note tokens) and `Y` (the next chord for each window, as four note numbers). `num_classes` is the number of different tokens, including 0 for rest.

### Model

The `Bach` class has two parts:

- **An encoder** (`encode`) that reads the 256-token window and summarizes it as one feature vector. An embedding turns each note token into a 1000-number vector. Two bidirectional GRU layers (256 units in each direction) read the sequence, with dropout of 0.2 and 0.3 on their inputs. The last states of the forward and backward passes are joined and passed through a 128-unit linear layer with ReLU and layer normalization.
- **Four output heads**, one per voice, decided in the order bass, soprano, alto, tenor. Each head sees the encoder's features plus the notes of the voices decided before it: soprano gets the bass, alto gets bass and soprano, and tenor gets all three. This way the voices fit together instead of being guessed independently.

`forward` takes the window and the true next chord. It feeds the heads the *true* earlier voices, which is called **teacher forcing**. The heads return raw scores (logits); softmax is applied in the loss and when sampling.

### Train

- **Data split.** 20% of the windows are held back as a test set (`random_state=42`, the same split as the Keras version). The last 10% of the rest is used for validation.
- `run_epoch`: one pass over the data with a progress bar. It trains if given an optimizer, and otherwise just scores. The loss is the sum of the four voices' cross-entropy losses. It returns the total loss and each voice's loss and accuracy.
- `fit`: trains for a number of epochs and prints a summary after each. With `patience`, it stops after that many epochs without a better validation loss and restores the best epoch's weights. With `checkpoint_dir`, it saves each new best model.
- **Warm-up.** One epoch with batch size 256, using Adam at a learning rate of 0.01.
- **Main training.** Up to 10 more epochs with batch size 512, stopping early after 3 epochs without improvement. Checkpoints go to `snapshots/`, named with the date, epoch and validation loss, for example `bach-20261205-09-2.68.pt`. Each one also stores `num_classes` and `global_shift`, so you can generate from it without loading the data.
- **Loading a checkpoint.** A commented-out cell loads a saved checkpoint instead of training.

### Evaluate

Scores the trained model on the 20% test split, which it never saw during training. Prints loss and accuracy for each voice: S is soprano, A alto, T tenor and B bass.

### Generate

- `sample_step`: picks the next chord for a batch of windows. It runs the encoder once, then samples the voices in order: bass, then soprano given that bass, alto given both, and tenor given all three. Each head receives the notes that were actually sampled, just as it received the true notes during training. Before sampling, the scores are divided by a **temperature**: a low temperature makes safer, more repetitive choices, and a high temperature is more adventurous.
- `generate_batch`: generates many songs at once, one batched model call per step. Each new chord is added to its song and slides into that song's input window. After the requested number of chords, each song keeps going until it holds the same chord 3 times in a row, giving a cadence-like ending, or until 64 extra chords. Last, it drops all-rest rows, such as the song separator at the start of a seed.
- **Generate songs.** Makes 20 chorales. Each starts from a random test window that begins a real piece and generates 96 chords (six bars), plus the ending, at a random temperature near 0.7. Each result is shifted back to real MIDI pitches with `global_shift`, saved as `.mid`, rendered to `.wav`, plotted and given an audio player. Songs are numbered, and running the cell again continues the numbering, so earlier files are not overwritten.
- **Replay.** Re-plots and replays the most recent batch without generating new songs.

## Things to notice and try

This is working research code. A few design choices are worth understanding before you build on it.

**Design notes**

- During training, each head is given the *true* earlier voices. During generation, it gets the voices the model just sampled. If an early voice is sampled badly, the later voices still try to fit it. That keeps the chord coherent, but can carry a mistake forward.
- Validation during training uses the last 10% of the training split. The separate 20% test split is used for the Evaluate step and as the source of seeds.
- On a CUDA GPU, PyTorch uses the fast cuDNN implementation of the GRU layers automatically.
- A few pieces are defined but unused: `array_to_midi`, `insert_row_every_nth`, `display_piano_roll`, and the `tempo` arguments. They are left in as starting points.

**Questions to think about**

- Why transpose everything to C? What would change if you didn't?
- A window of 256 tokens is 64 sixteenth notes. How much musical context is that, and is it enough to remember a phrase?
- Why predict bass first? Try another order and compare.
- What do you hear at temperature 0.3 compared with 1.2?

**Ideas for extending it**

- Turn on `insert_row_every_nth` so the model sees bar lines, then compare rhythm and phrasing.
- Replace the GRUs with an LSTM or a small Transformer, or try a longer or shorter window.
- Change the order in which the voices are decided, for example soprano first, and compare test accuracy and how the results sound.
- Compare the test accuracy of each voice. Which is hardest to predict, and why might that be?
- Add a learning-rate schedule such as `torch.optim.lr_scheduler.ReduceLROnPlateau` and see whether it reaches a lower validation loss.
