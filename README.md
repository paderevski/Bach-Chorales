# Bach Chorales

A small recurrent network that learns Bach's four-part chorales and then composes new ones. It writes music one chord at a time. Given the last 64 time steps, the model predicts the next soprano, alto, tenor and bass notes. That chord is added to the music and fed back in to predict the next one.

The model is written in PyTorch.

| File | What it is |
|---|---|
| `Bach_Chorales_Torch.py` | The current version, as a plain Python script for running from the command line. It trains the model and saves the new songs as MIDI and MP3 (see [Running the script](#running-the-script)). This README describes it. |
| `Bach_Chorales_Torch.ipynb` | The same code as a notebook, with a piano roll and an audio player for each new song (see [Running the notebook](#running-the-notebook)). |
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

2. **FluidSynth** turns MIDI into audio, and **ffmpeg** converts that audio to MP3.

   ```bash
   brew install fluidsynth ffmpeg        # macOS
   sudo apt install fluidsynth ffmpeg    # Debian / Ubuntu
   ```

3. **A soundfont** named `font.sf2` in the project folder. Any General MIDI soundfont works. On Debian/Ubuntu, `apt install fluid-soundfont-gm` provides one at `/usr/share/sounds/sf2/FluidR3_GM.sf2`. The script copies that file to `font.sf2` every time it starts, replacing any `font.sf2` already there. On other systems the copy just fails with a message, so put your own `font.sf2` in place. Soundfonts are large, so `.sf2` files are not committed.

The code picks the fastest device it finds: a CUDA GPU, then an Apple Silicon GPU (`mps`), then the CPU. It prints which one it chose.

## Running the script

```bash
python Bach_Chorales_Torch.py
```

The script runs the whole pipeline: it loads the data, trains, scores the model on the test set, and writes 20 new chorales to `generated_songs/`. Each song is saved as a `.mid` file, rendered to a WAV with FluidSynth, and converted to an `.mp3` with ffmpeg. The WAV is deleted once the MP3 exists; if ffmpeg is missing or fails, the WAV is kept. Plotting and audio playback only make sense in a notebook, so they are commented out.

## Running the notebook

Open `Bach_Chorales_Torch.ipynb` and run the cells in order. It runs the same code as the script, and saves the same `.mid` and `.mp3` files. It also shows a piano roll and an audio player for each new song, and its last cell replays the most recent batch. The audio players store the sound inside the notebook, which can make the file large. Use **Clear All Outputs** before saving or committing it.

The script and the notebook should stay the same. If you change one, make the same change in the other. Each `# In[ ]:` marker in the script is the start of a notebook cell.

## How the code works

The sections below follow the notebook's headings, which also appear as comments in the script. Function names are given so you can find each one quickly.

### Setup

- **Soundfont.** Copies the Debian/Ubuntu General MIDI soundfont to `font.sf2`. The FluidSynth install line is commented out.
- **Imports and device.** Imports PyTorch, NumPy, pandas, scikit-learn's `train_test_split`, `mido` and `pretty_midi` for MIDI, `librosa` and matplotlib for plots, and `tqdm` for progress bars. Then chooses the device.

### Preprocess (function definitions)

These cells only define functions; nothing runs yet.

**MIDI output**

- `quartet_to_midi`: turns a (time steps × 4) SATB array into a MIDI file. Each voice gets its own track, channel and instrument: violin, viola, cello and contrabass. A voice that repeats the same pitch is held rather than re-struck, 0 is a rest, and the final chord is held a little longer.
- `array_to_midi`: the same idea for a single melody line, played on piano. It is not currently used.

**Key detection and transposition**

- `closest_major` and `closest_minor`: fold every note in a song into one of 12 pitch classes and make a histogram. They then compare it with a major or minor triad template (root, third, fifth) in each of the 12 keys. The key with the smallest distance wins.
- `closest_key`: runs both and returns whichever of major or minor fits better. Every chorale is transposed to C, so the model doesn't have to learn the same patterns in 12 keys.
- `insert_row_every_nth`: inserts a marker row every 16 steps (one bar), to give a sense of the beat. Nothing calls it.

**Building the dataset**

- `load_files`: reads every CSV in the folder (in name order) and transposes each one to C. It moves each chorale at most 6 semitones up or down, so voices stay in range. Each chorale is flattened into a 1-D stream, S, A, T, B, S, A, T, B…, and the function returns a list with one stream per chorale.
- `get_windows`: cuts each chorale into examples separately, so no window spans two pieces. It adds one rest time step (`[0,0,0,0]`) at the start and end of each chorale. Each input is 256 tokens, which is 64 time steps or four bars. Each target is the next 4 tokens: the next chord. The window slides forward one time step (4 tokens) at a time. A chorale shorter than one window gives no examples.
- `get_zero_rows`: finds windows that begin with `[0,0,0,0]`. They become the seeds for generation. Because of the rest added at the start of each chorale, every chorale's opening window is one of them. A few others begin just after a moment in the middle of a piece where all four voices rest: 8 of the 54 seeds from the test chorales.

**Visualization**

- `display_piano_roll` and `plot_piano_roll`: draw a MIDI file as a piano roll, with time across and pitch up the side. Only `plot_piano_roll` is used.

### Load Data

1. **Split by chorale.** `load_files` reads the 229 chorales in `bach/train`. 20% of the chorales (46) are held back for testing, then 10% of the rest (19) for validation, leaving 164 for training (`random_state=42`). Splitting whole chorales, before cutting windows, means the test and validation pieces are music the model has never seen. Splitting windows instead would leak: overlapping windows from the same piece would land on both sides of the split.
2. **Augment the training chorales.** Each training chorale is also transposed by every amount from 5 semitones down to 5 up (`TRANSPOSE = range(-5, 6)`), giving 11 versions of each, 1,804 in all. Validation and test chorales are left in C.
3. **Encode.** `global_shift` is chosen so the lowest note in the augmented training set becomes token 1, and `num_classes` is the number of tokens from 0 (rest) to the highest note. `encode_chorales` applies the shift to every set. It stops with an error if a validation or test chorale has a note outside that range, rather than silently treating it as a rest.
4. **Window.** `get_windows` turns each set into `X_*` (windows of note tokens) and `Y_*` (the next chord for each window, as four note numbers), for train, validation and test.

### Model

The `Bach` class has two parts:

- **An encoder** (`encode`) that reads the 256-token window and summarizes it as one feature vector. An embedding turns each note token into a 128-number vector. Two bidirectional LSTM layers (256 units in each direction) read the sequence, with dropout of 0.4 and 0.5 on their inputs. The last hidden states of the forward and backward passes are joined and passed through a 128-unit linear layer with ReLU and layer normalization.
- **Four output heads**, one per voice, decided in the order bass, soprano, alto, tenor. Each head sees the encoder's features plus the notes of the voices decided before it: soprano gets the bass, alto gets bass and soprano, and tenor gets all three. This way the voices fit together instead of being guessed independently.

`forward` takes the window and the true next chord. It feeds the heads the *true* earlier voices, which is called **teacher forcing**. The heads return raw scores (logits); softmax is applied in the loss and when sampling.

### Train

- **Datasets.** The train, validation and test windows from Load Data are wrapped as PyTorch datasets.
- `run_epoch`: one pass over the data with a progress bar. It trains if given an optimizer, and otherwise just scores. The loss is the sum of the four voices' cross-entropy losses. It returns the total loss and each voice's loss and accuracy.
- `fit`: trains for a number of epochs and prints a summary after each, including the learning rate for the next epoch. With `patience`, it stops after that many epochs without a better validation loss and restores the best epoch's weights. With `checkpoint_dir`, it saves each new best model. With `scheduler`, it passes each epoch's validation loss to the learning-rate scheduler.
- **Optimizer and schedule.** AdamW at a learning rate of 0.002 with weight decay 0.01. A `ReduceLROnPlateau` scheduler halves the learning rate whenever the validation loss fails to improve for an epoch.
- **Warm-up.** One epoch with batch size 1024.
- **Main training.** Up to 40 more epochs with batch size 1024, stopping early after 3 epochs without improvement. Checkpoints go to `snapshots/`, named with the date, epoch and validation loss, for example `bach-20261205-09-2.68.pt`. Each one also stores `num_classes` and `global_shift`, so you can generate from it without loading the data.
- **Loading a checkpoint.** A commented-out cell loads a saved checkpoint instead of training.

### Evaluate

Scores the trained model on the test chorales, which it never saw during training. Prints loss and accuracy for each voice: S is soprano, A alto, T tenor and B bass.

These numbers aren't comparable with the Keras version or earlier versions of this code. Those split by window, so their test windows overlapped training windows from the same pieces, which made their scores look better than they were.

### Generate

- `sample_step`: picks the next chord for a batch of windows. It runs the encoder once, then samples the voices in order: bass, then soprano given that bass, alto given both, and tenor given all three. Each head receives the notes that were actually sampled, just as it received the true notes during training. Before sampling, the scores are divided by a **temperature**: a low temperature makes safer, more repetitive choices, and a high temperature is more adventurous.
- `generate_batch`: generates many songs at once, one batched model call per step. Each new chord is added to its song and slides into that song's input window. After the requested number of chords, each song keeps going until it holds the same chord 3 times in a row, giving a cadence-like ending, or until 64 extra chords. Last, it drops all-rest rows, such as the rest at the start of a seed.
- **Generate songs.** Makes 20 chorales. Each starts from a random seed, usually the opening of a test chorale, and generates 96 chords (six bars), plus the ending, at a random temperature near 0.7. Each result is shifted back to real MIDI pitches with `global_shift`, saved as `.mid`, rendered with FluidSynth and converted to `.mp3`. Songs are numbered from a random starting point, and running the generation again in the same session continues the numbering, so earlier files are not overwritten.

## Things to notice and try

This is working research code. A few design choices are worth understanding before you build on it.

**Design notes**

- During training, each head is given the *true* earlier voices. During generation, it gets the voices the model just sampled. If an early voice is sampled badly, the later voices still try to fit it. That keeps the chord coherent, but can carry a mistake forward.
- Training, validation and test use separate chorales. The test chorales are used for the Evaluate step and as the source of seeds, so every song starts from music the model didn't train on.
- Every chorale is first transposed to C, and then the training copies are transposed again by up to 5 semitones each way. The model learns from music in many keys, but is validated, tested and seeded in C, so the songs it writes start in C.
- On a CUDA GPU, PyTorch uses the fast cuDNN implementation of the LSTM layers automatically.
- A few pieces are defined but unused: `array_to_midi`, `insert_row_every_nth`, `display_piano_roll`, and the `tempo` arguments. They are left in as starting points.

**Questions to think about**

- Why transpose everything to C, and then augment by transposing the training set again? What does each step give the model?
- A window of 256 tokens is 64 sixteenth notes. How much musical context is that, and is it enough to remember a phrase?
- Why predict bass first? Try another order and compare.
- What do you hear at temperature 0.3 compared with 1.2?

**Ideas for extending it**

- Turn on `insert_row_every_nth` so the model sees bar lines, then compare rhythm and phrasing.
- Replace the LSTMs with GRUs or a small Transformer, or try a longer or shorter window.
- Change the order in which the voices are decided, for example soprano first, and compare test accuracy and how the results sound.
- Compare the test accuracy of each voice. Which is hardest to predict, and why might that be?
- Widen or narrow the transposition range, or turn augmentation off, and compare test loss on the held-out chorales.
