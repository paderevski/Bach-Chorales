#!/usr/bin/env python
# coding: utf-8

# # Bach Chorales (PyTorch)

# A Bach Chorale generator based on a small bidirectional LSTM network, in PyTorch. Trains all four voices simultaneously, with teacher forcing per voice: bass is predicted first, then soprano given the bass, alto given bass and soprano, tenor given all three.
#
# First install needed libraries

# In[33]:


import os

# os.system("apt install fluidsynth")
os.system("cp /usr/share/sounds/sf2/FluidR3_GM.sf2 ./font.sf2")


# Imports, and pick the fastest device available (CUDA GPU, Apple Silicon GPU, or CPU)

# In[34]:


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm.auto import tqdm
import pandas as pd
import numpy as np
import os
import copy
import time
from IPython.display import Audio, display
import matplotlib.pyplot as plt
import mido
from mido import Message, MetaMessage, MidiFile, MidiTrack
from sklearn.model_selection import train_test_split
import pretty_midi
import librosa
import librosa.display
import random
import datetime
import warnings

PATH = "."

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("Using device:", device)


# The next set of cells defines all the functions needed to load and process the music data. Music is transposed to C major (or minor) by analyzing the frequency of scale tones in the original song. Data is loaded into a numpy array and then processed into windows suitable for RNN training. The outputs are encoded as categorical variables corresponding to notes.

# ## Preprocess

# In[35]:


def quartet_to_midi(chorale, midi_file, tempo=120):
    """Convert an SATB array from the JSB Chorales dataset to MIDI.

    Each row is one 16th-note time step; columns are soprano, alto, tenor, bass;
    values are MIDI note numbers (0 = rest). Each voice gets its own track and
    its own channel, with its own instrument on that channel."""
    mid = MidiFile(type=1)
    ticks_per_beat = mid.ticks_per_beat
    ticks_per_step = ticks_per_beat // 4  # 16th notes

    # Tempo / conductor track
    conductor = MidiTrack()
    mid.tracks.append(conductor)
    conductor.append(MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo), time=0))
    conductor.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    names = ["Soprano", "Alto", "Tenor", "Bass"]
    programs = [40, 41, 42, 43]  # violin, viola, cello, contrabass
    velocity = 100
    for voice in range(4):
        channel = voice  # one channel per voice (never 9, the drum channel)
        track = MidiTrack()
        mid.tracks.append(track)
        track.append(MetaMessage("track_name", name=names[voice], time=0))
        track.append(
            Message("program_change", program=programs[voice], channel=channel, time=0)
        )

        prev_note = 0
        now = 0
        last_event = 0
        for notes in chorale:
            midi_note = int(notes[voice])
            if midi_note != prev_note:
                if prev_note > 0:  # end the sounding note (nothing to end after a rest)
                    track.append(
                        Message(
                            "note_off",
                            note=prev_note,
                            velocity=0,
                            time=now - last_event,
                            channel=channel,
                        )
                    )
                    last_event = now
                if midi_note > 0:
                    track.append(
                        Message(
                            "note_on",
                            note=midi_note,
                            velocity=velocity,
                            time=now - last_event,
                            channel=channel,
                        )
                    )
                    last_event = now
            prev_note = midi_note
            now += ticks_per_step
        if prev_note > 0:  # hold the final chord a little longer (fermata)
            track.append(
                Message(
                    "note_off",
                    note=prev_note,
                    velocity=0,
                    time=now - last_event + ticks_per_step * 12,
                    channel=channel,
                )
            )
    mid.save(midi_file)
    print(f"Saved MIDI file to {midi_file}")


# In[36]:


def array_to_midi(notes, midi_file, tempo=120):
    """Convert a single note array to MIDI."""
    # Create a new MIDI file with a single track
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)

    # Set tempo (500000 microseconds per beat = 120 BPM)
    tempo_value = 500000  # in microseconds per beat
    track.append(Message("program_change", program=0, time=0))  # Piano

    # Each row in the CSV represents a time step (e.g., a 16th note)
    # Each column represents a voice (soprano, alto, tenor, bass)
    # The values represent MIDI note numbers

    ticks_per_beat = mid.ticks_per_beat
    # Let's use 16th notes (1/4 of a beat)
    ticks_per_step = ticks_per_beat // 4

    # Process each time step
    active_notes = {}  # To keep track of currently playing notes

    velocity = 100
    prev_note = 0
    now = 0
    last_event = 0
    voice = 0
    for note in notes[0]:
        note_id = (voice, note)

        # Convert to integer MIDI note number
        midi_note = int(note)
        if midi_note == prev_note:
            pass
        else:
            track.append(
                Message(
                    "note_off",
                    note=prev_note,
                    velocity=0,
                    time=now - last_event,
                    channel=voice % 16,
                )
            )
            track.append(
                Message(
                    "note_on",
                    note=midi_note,
                    velocity=velocity,
                    time=0,
                    channel=voice % 16,
                )
            )
            last_event = now
        prev_note = midi_note
        now = now + ticks_per_step

    # Save the MIDI file
    mid.save(midi_file)
    print(f"Saved MIDI file to {midi_file}")


# In[37]:


def closest_major(song):
    """Return a key 0-11 corresponding to the closest major key to the given song"""
    song = np.reshape(song, song.shape[0] * song.shape[1])
    song = song - 60
    song = song % 12
    major = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]) / 3
    target = np.histogram(song, bins=np.arange(13) - 0.5)[0]
    target = target / np.sum(target)
    result = 0
    for i in range(12):
        key = np.roll(major, i)
        dist = np.sum(np.abs(key - target))
        if dist < result or result == 0:
            result = dist
            result_key = i
    return result_key, result


# In[38]:


def closest_minor(song):
    """Return a key 0-11 corresponding to the closest minor key to the given song"""
    song = np.reshape(song, song.shape[0] * song.shape[1])
    song = song - 60
    song = song % 12
    minor = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]) / 3
    target = np.histogram(song, bins=np.arange(13) - 0.5)[0]
    target = target / np.sum(target)
    result = 0
    for i in range(12):
        key = np.roll(minor, i)
        dist = np.sum(np.abs(key - target))
        if dist < result or result == 0:
            result = dist
            result_key = i
    return result_key, result


# In[39]:


def closest_key(song):
    """Return a key 0-11 corresponding to the closest key to the given song"""
    major_key, major_dist = closest_major(song)
    minor_key, minor_dist = closest_minor(song)
    if major_dist < minor_dist:
        return major_key
    else:
        return minor_key


# In[40]:


def insert_row_every_nth(A, skip=16):
    # Create a new matrix with enough rows to accommodate the insertions
    new_rows = A.shape[0] + A.shape[0] // skip
    new_A = np.zeros((new_rows, A.shape[1]), dtype=A.dtype)

    # Iterate through the rows of the original matrix
    new_index = 0
    new_A[new_index] = [1, 1, 1, 1]  # Insert the new row
    new_index += 1
    for i in range(A.shape[0] - 1):
        # Copy the original row
        new_A[new_index] = A[i]
        new_index += 1

        # Insert a new row every 16th row
        if (i + 1) % skip == 0 and i < A.shape[0] - 1:
            new_A[new_index] = [1, 1, 1, 1]  # Insert the new row
            new_index += 1
    return new_A


# In[41]:


def load_files(directory):
    """Load each chorale separately and transpose it to C major/minor."""
    chorales = []
    csv_files = sorted(
        os.path.join(directory, file)
        for file in os.listdir(directory)
        if file.endswith(".csv")
    )
    for file in csv_files:
        df = pd.read_csv(file)
        dm = np.array(df)
        key = closest_key(dm)
        if key > 6:
            key -= 12
        dm[dm > 0] -= key
        chorales.append(dm.reshape(-1))
    return chorales


# In[42]:


def get_windows(chorales, width=256, encoded=True):
    """Create windows within each chorale, with a rest at each boundary."""
    X = []
    Y = []
    for chorale in chorales:
        rest = np.zeros(4, dtype=chorale.dtype)
        dm = np.concatenate((rest, chorale, rest))
        for i in range(0, len(dm) - width - 4 + 1, 4):
            X.append(dm[i : i + width])
            Y.append(dm[i + width : i + width + 4])
    if not X:
        raise ValueError(f"No chorales are long enough to make windows of width {width}")
    X = np.array(X)
    Y = np.array(Y)
    if encoded:
        X = X.reshape(X.shape[0], X.shape[1])
    else:
        X = X.reshape(X.shape[0], X.shape[1], 1)
    print("X shape: ", X.shape)
    print("Y shape: ", Y.shape)
    return X, Y


# In[43]:


def get_zero_rows(A):
    """Return the rows of A that start with [0, 0, 0, 0]"""
    rows_starting_with_zeros = []
    for i in range(len(A)):
        if np.array_equal(A[i][:4], [0, 0, 0, 0]):
            rows_starting_with_zeros.append(A[i])

    print(
        f"Number of rows in X_test starting with [0, 0, 0, 0]: {len(rows_starting_with_zeros)}"
    )
    return rows_starting_with_zeros


# In[44]:


def display_piano_roll(midi_file_path):
    """Displays a piano roll representation of a MIDI file."""
    try:
        midi_data = pretty_midi.PrettyMIDI(midi_file_path)
        piano_roll = midi_data.get_piano_roll(fs=100)  # Adjust fs for resolution

        plt.figure(figsize=(10, 6))
        librosa.display.specshow(
            piano_roll,
            hop_length=1,
            sr=100,
            x_axis="time",
            y_axis="cqt_note",
            cmap="Blues",
        )
        plt.title("Piano Roll")
        plt.show()

    except Exception as e:
        print(f"Error processing MIDI file: {e}")


# In[45]:


warnings.filterwarnings("ignore", category=UserWarning)


def plot_piano_roll(midi_file_path, start_pitch=36, end_pitch=84, fs=100):
    pm = pretty_midi.PrettyMIDI(midi_file_path)
    # Use librosa's specshow function for displaying the piano roll
    librosa.display.specshow(
        pm.get_piano_roll(fs)[start_pitch:end_pitch],
        hop_length=1,
        sr=fs,
        x_axis="time",
        y_axis="cqt_note",
        fmin=pretty_midi.note_number_to_hz(start_pitch),
    )
    plt.title(midi_file_path)
    plt.show()


# ## Load Data

# In[46]:


print("Running Script...")

chorales = load_files(directory=f"{PATH}/bach/train")
train_chorales, test_chorales = train_test_split(
    chorales, test_size=0.2, random_state=42
)
train_chorales, val_chorales = train_test_split(
    train_chorales, test_size=0.1, random_state=42
)

# Augment only the training chorales by transposing them; validation and test stay untouched
TRANSPOSE = range(-5, 6)


def transpose(chorale, semitones):
    shifted = chorale.copy()
    shifted[shifted > 0] += semitones
    return shifted


train_chorales = [transpose(c, k) for c in train_chorales for k in TRANSPOSE]

train_notes = np.concatenate(train_chorales)
global_shift = int(train_notes[train_notes > 0].min()) - 1
num_classes = int(train_notes.max()) - global_shift + 1  # 0 = rest


def encode_chorales(chorales):
    encoded = []
    for chorale in chorales:
        notes = chorale.copy()
        notes[notes > 0] -= global_shift
        if np.any((notes < 0) | (notes >= num_classes)) or np.any(
            (chorale > 0) & (notes == 0)
        ):
            raise ValueError("Chorale contains notes outside the training vocabulary")
        encoded.append(notes)
    return encoded


X_train, Y_train = get_windows(encode_chorales(train_chorales))
X_val, Y_val = get_windows(encode_chorales(val_chorales))
X_test, Y_test = get_windows(encode_chorales(test_chorales))
print("num_classes:", num_classes)


# ## Model
# The encoder reads the 256-token window (64 time steps of S, A, T, B) and summarizes it as one feature vector. Each voice has its own output head; each head also sees the voices decided before it (the true notes during training, the sampled notes during generation). The heads return logits; softmax is applied in the loss and when sampling.

# In[47]:

print("Creating training class...")


class Bach(nn.Module):
    def __init__(self, num_classes, embed_dim=128, hidden=256, features=128):
        super().__init__()
        self.num_classes = num_classes
        C = num_classes
        self.embed = nn.Embedding(C + 1, embed_dim)
        # Dropout on each LSTM layer's input (like Keras' LSTM(dropout=...)); cuDNN is used automatically on CUDA
        self.drop1 = nn.Dropout(0.4)
        self.lstm1 = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(0.5)
        self.lstm2 = nn.LSTM(2 * hidden, hidden, batch_first=True, bidirectional=True)
        self.project = nn.Sequential(
            nn.Linear(2 * hidden, features), nn.ReLU(), nn.LayerNorm(features)
        )
        self.headB = nn.Linear(features, C)
        self.headS = nn.Linear(features + C, C)
        self.headA = nn.Linear(features + 2 * C, C)
        self.headT = nn.Linear(features + 3 * C, C)

    def encode(self, window):
        """(batch, 256) tokens -> (batch, features)"""
        h, _ = self.lstm1(self.drop1(self.embed(window)))
        _, (h_n, _) = self.lstm2(self.drop2(h))
        # last forward state + last backward state (the backward pass ends at the first token)
        return self.project(torch.cat([h_n[0], h_n[1]], dim=-1))

    def forward(self, window, targets):
        """Teacher-forced logits for all four voices. targets: (batch, 4) true tokens, columns S, A, T, B.
        Returns logits in the same order (S, A, T, B)."""
        f = self.encode(window)
        one_hot = lambda col: F.one_hot(targets[:, col], self.num_classes).float()
        b, s, a = one_hot(3), one_hot(0), one_hot(1)
        logits_B = self.headB(f)
        logits_S = self.headS(torch.cat([f, b], dim=-1))
        logits_A = self.headA(torch.cat([f, b, s], dim=-1))
        logits_T = self.headT(torch.cat([f, b, s, a], dim=-1))
        return logits_S, logits_A, logits_T, logits_B


model = Bach(num_classes).to(device)
print(model)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")


# ## Train

# In[ ]:


VOICES = ["S", "A", "T", "B"]

# Chorales were split before windowing: 20% test, then 10% of the remainder for validation.
to_tensors = lambda x, y: TensorDataset(
    torch.as_tensor(x, dtype=torch.long), torch.as_tensor(y, dtype=torch.long)
)
train_set = to_tensors(X_train, Y_train)
val_set = to_tensors(X_val, Y_val)
test_set = to_tensors(X_test, Y_test)
print(f"train {len(train_set)}, validation {len(val_set)}, test {len(test_set)}")


def run_epoch(model, loader, optimizer=None, desc=None):
    """One pass over loader, with a progress bar. Trains if an optimizer is given, otherwise just scores.
    Returns the total loss and each voice's loss and accuracy."""
    training = optimizer is not None
    model.train(training)
    # Running totals stay on the device, so the GPU isn't made to wait for the CPU after every batch
    loss_sum = torch.zeros(4, device=device)
    correct = torch.zeros(4, device=device)
    count = 0
    pin = (
        device.type == "cuda"
    )  # add this line: non-blocking copies are only safe from pinned memory on CUDA

    bar = tqdm(
        loader,
        desc=desc or ("train" if training else "eval"),
        unit="batch",
        leave=False,
    )
    with torch.set_grad_enabled(training):
        for step, (xb, yb) in enumerate(bar, 1):
            xb, yb = xb.to(device, non_blocking=pin), yb.to(device, non_blocking=pin)
            logits = model(xb, yb)
            losses = [F.cross_entropy(l, yb[:, v]) for v, l in enumerate(logits)]
            loss = sum(losses)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = len(xb)
            count += n
            loss_sum += torch.stack([l.detach() for l in losses]) * n
            correct += torch.stack(
                [(l.argmax(-1) == yb[:, v]).sum() for v, l in enumerate(logits)]
            ).float()
            if step % 10 == 0 or step == len(
                loader
            ):  # reading the totals back waits for the GPU, so not every batch
                bar.set_postfix(
                    loss=f"{loss_sum.sum().item() / count:.3f}",
                    acc=f"{correct.mean().item() / count:.3f}",
                )
    loss_sum, correct = loss_sum.cpu().numpy(), correct.cpu().numpy()
    result = {"loss": loss_sum.sum() / count}
    for v, name in enumerate(VOICES):
        result[f"{name}_loss"] = loss_sum[v] / count
        result[f"{name}_acc"] = correct[v] / count
    return result


def summary(r):
    return f"loss {r['loss']:.3f} | " + " ".join(
        f"{v} {r[v + '_acc']:.3f}" for v in VOICES
    )


def fit(
    model, optimizer, epochs, batch_size, patience=None, checkpoint_dir=None, scheduler=None
):
    """Train for up to epochs. With patience, stop after that many epochs without a better
    validation loss and restore the best weights. With checkpoint_dir, save each new best.
    A plateau scheduler, if provided, is stepped after each validation epoch.
    """
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, pin_memory=pin
    )
    val_loader = DataLoader(val_set, batch_size=1024, pin_memory=pin)
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train = run_epoch(
            model, train_loader, optimizer, desc=f"epoch {epoch}/{epochs} train"
        )
        val = run_epoch(model, val_loader, desc=f"epoch {epoch}/{epochs} val")
        if scheduler is not None:
            scheduler.step(val["loss"])
        print(
            f"epoch {epoch:2d} ({time.time() - start:.0f}s)  train: {summary(train)}  ||  val: {summary(val)}"
            f"  ||  next lr: {optimizer.param_groups[0]['lr']:.6g}"
        )
        if val["loss"] < best_loss:
            best_loss, bad_epochs = val["loss"], 0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_dir:
                os.makedirs(checkpoint_dir, exist_ok=True)
                path = f"{checkpoint_dir}/bach-{datetime.datetime.now():%Y%m%d}-{epoch:02d}-{val['loss']:.2f}.pt"
                torch.save(
                    {
                        "model": best_state,
                        "num_classes": num_classes,
                        "global_shift": int(global_shift),
                    },
                    path,
                )
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                print(f"no improvement for {patience} epochs, stopping")
                break
    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)  # keep the best epoch, not the last one
    return best_loss


optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=1, threshold=0
)

# One warm-up epoch
fit(model, optimizer, epochs=1, batch_size=1024, scheduler=scheduler)


# In[ ]:


fit(
    model,
    optimizer,
    epochs=40,
    batch_size=1024,
    patience=3,
    checkpoint_dir=f"{PATH}/snapshots",
    scheduler=scheduler,
)


# Optional: load a saved checkpoint instead of training (set the file name).

# In[ ]:


# checkpoint = torch.load(f"{PATH}/snapshots/bach-YYYYMMDD-NN-L.LL.pt", map_location=device)
# model = Bach(checkpoint["num_classes"]).to(device)
# model.load_state_dict(checkpoint["model"])
# global_shift = checkpoint["global_shift"]


# ## Evaluate
# Score the trained model on the 20% test split, which it never saw during training.

# In[ ]:


results = run_epoch(model, DataLoader(test_set, batch_size=1024))
# Per-voice loss and accuracy (S = soprano, A = alto, T = tenor, B = bass)
for name, value in results.items():
    print(f"{name:>8}: {value:.3f}")


# ## Generate

# In[ ]:


@torch.no_grad()
def sample_step(model, windows, temperatures):
    """Pick the next (S, A, T, B) group for a batch of windows.

    windows: (batch, 256) long tensor on device; temperatures: (batch, 1) float tensor on device.
    Bass first, then soprano given that bass, alto given bass and soprano, tenor given all three.
    Each head sees the notes that were actually sampled, as it saw the true notes in training.
    """
    f = model.encode(windows)

    def sample(head, *given):
        logits = head(torch.cat([f, *given], dim=-1)) / temperatures
        note = torch.multinomial(F.softmax(logits, dim=-1), 1)[:, 0]
        return note, F.one_hot(note, model.num_classes).float()

    b, b_hot = sample(model.headB)
    s, s_hot = sample(model.headS, b_hot)
    a, a_hot = sample(model.headA, b_hot, s_hot)
    t, _ = sample(model.headT, b_hot, s_hot, a_hot)
    return torch.stack([s, a, t, b], dim=1)  # same column order as the data


def generate_batch(model, seeds, num, temperatures, max_ending=64):
    """Generate one song per seed window, all at once (one batched model call per step).

    seeds: (batch, 256) array of note tokens; temperatures: one per song.
    Each song gets num groups, then keeps going until a chord is held
    (same chord 3 times in a row), or until max_ending more groups have been generated.
    Returns a list of (time_steps, 4) arrays (S, A, T, B)."""
    model.eval()
    seeds = np.asarray(seeds, dtype=np.int64)
    windows = torch.as_tensor(seeds, device=device)
    temps = torch.as_tensor(
        np.asarray(temperatures, dtype=np.float32), device=device
    ).reshape(-1, 1)
    batch = len(seeds)

    generated = []
    length = np.full(batch, num + max_ending)
    done = np.zeros(batch, dtype=bool)
    count = np.zeros(batch, dtype=int)
    prev = np.zeros((batch, 4), dtype=np.int64)
    for i in range(num + max_ending):
        print("." if i < num else "o", end="")
        nxt_t = sample_step(model, windows, temps)
        windows = torch.cat([windows[:, 4:], nxt_t], dim=1)
        nxt = nxt_t.cpu().numpy()
        generated.append(nxt)
        if i >= num:  # ending: stop each song once it holds a chord
            same = np.all(nxt == prev, axis=1)
            count = np.where(same, count + 1, 0)
            prev = nxt
            finished = ~done & (count >= 3)
            length[finished] = i + 1
            done |= finished
            if done.all():
                break
    print()

    generated = np.stack(generated, axis=1)  # (batch, steps, 4)
    songs = []
    for k in range(batch):
        song = np.concatenate(
            [seeds[k], generated[k, : length[k]].reshape(-1)]
        ).reshape(-1, 4)
        songs.append(
            song[~np.all(song == 0, axis=1)]
        )  # drop all-rest rows (including the seed's start marker)
    return songs


# In[ ]:


outpath = f"{PATH}/generated_songs"
os.makedirs(outpath, exist_ok=True)
seed = get_zero_rows(X_test)
gen_length = 96
num_songs = 20
try:
    song_id = last_song_id + 1  # continue numbering after the previous batch
except NameError:
    song_id = random.randrange(1, 100) * 500

# Generate the whole batch at once: each step runs every song through the model together
seeds = np.stack([seed[random.randrange(len(seed))] for _ in range(num_songs)])
temperatures = [max(0.3, random.gauss(0.7, 0.1)) for _ in range(num_songs)]
songs = generate_batch(model, seeds, gen_length, temperatures)

for i, song in zip(range(song_id, song_id + num_songs), songs):
    song_shifted = song.copy()
    song_shifted[song_shifted > 0] += global_shift
    quartet_to_midi(song_shifted, f"{outpath}/chorale-{i}.mid")
    os.system(f"fluidsynth -ni -F {outpath}/chorale-{i}.wav -r 44100 font.sf2 {outpath}/chorale-{i}.mid")
    # Requires ffmpeg (apt install ffmpeg); the intermediate wav is deleted once converted
    if os.system(f"ffmpeg -y -loglevel error -i {outpath}/chorale-{i}.wav -codec:a libmp3lame -q:a 2 {outpath}/chorale-{i}.mp3") == 0:
        os.remove(f"{outpath}/chorale-{i}.wav")
    # plot_piano_roll(f"{outpath}/chorale-{i}.mid")
    # display(Audio(f'{outpath}/chorale-{i}.wav'))

first_song_id = song_id
last_song_id = i


# In[ ]:
