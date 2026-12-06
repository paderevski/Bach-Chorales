# Ideas for the chorale model

A running list of ideas for changing how the model represents the music, with what the data and published work say about each.

## 1. Intervals (deltas) instead of absolute notes

**Idea.** Store the first chord as absolute notes, then each later note as the difference in half steps from the previous one.

**What it changes.** The embedding treats every token as an unrelated symbol. With absolute notes, C→E and D→F♯ are different token pairs, and the model has to learn that they're the same move. With deltas, both are `+4`, so the same musical idea always looks the same.

**Why replacing absolute notes would probably hurt:**

- **Windows lose their anchor.** The model reads a 64-step window that slides through the piece, so most windows wouldn't contain the absolute first chord. Each window would need its own absolute starting chord.
- **Harmony needs absolute pitch.** Clashes between voices, voice ranges and fit with the key all depend on absolute pitch. With deltas, the LSTM would have to keep a running sum of each voice over 64 steps, which LSTMs do unreliably.
- **Generation would drift.** One bad delta moves a voice for good, with nothing to pull it back.
- **Much of the benefit is already there.** Transposing every chorale to C and augmenting across 11 keys already teaches the model that patterns repeat in every key. Because everything is in C, absolute tokens also carry scale degree, which deltas would lose.

**Evidence:**

- Conklin & Witten's "multiple viewpoint" models, trained on Bach chorales, predict best by combining pitch, interval and other views of the music, rather than using any one alone. Whorley et al. extended this to four-part harmony.
- Lattner et al. (2018) and a companion paper on predicting music from learned intervals argue that relative pitch generalises better and makes the data less sparse.
- Johnson (2017) builds pitch invariance into the architecture rather than discarding absolute position.
- The BEAT paper uses "first pitch absolute, the rest relative" and found it better on its benchmark. But the authors note that absolute encoding can be more sample-efficient when data is limited, and 229 chorales is limited.
- A 2025 study of interval tokenization found it helps on several analysis tasks, with the best settings depending on the task.

**Experiment to try.** Keep predicting absolute notes, and add interval embeddings to the input. Each token gets its absolute-note embedding plus an embedding of the interval from the same voice's previous note (and optionally from the voice above). Rests need their own interval token. Because the targets don't change, validation and test loss stay directly comparable with earlier runs.

## 2. One token per chord

**Idea.** Give each distinct SATB chord its own number, and predict the next chord as a single one-hot choice.

**What the data shows** (from the training chorales after transposing to C):

| | Every 16th-note step | Only where the chord changes |
|---|---|---|
| Distinct SATB chords in training | 3,784 | 3,784 |
| Chords seen only once | 220 | 1,926 (about half) |
| Share of training steps covered by the 100 most common chords | 40% | 31% |
| Test chord events whose chord never appears in training | 15.7% | 19.9% |
| ...even after ×11 augmentation (vocabulary grows to 21,538) | 6.1% | 8.1% |

**Why it would probably hurt as an output:**

- **It can't produce new chords.** A one-hot output gives almost no probability to any chord missing from training, and about one test chord change in five is exactly that. The current output heads can produce any combination of notes.
- **The current heads already predict the chord as a whole.** They pick bass, then soprano given the bass, alto given both, and tenor given all three. Multiplying those together gives the probability of the full chord, so a single chord softmax wouldn't let the model express anything new. What the current heads add is sharing: what the bass head learns from one chord carries over to every other chord with the same bass.
- **The data is spread thin.** With thousands of classes, many seen once, most chords get too few examples to learn from.

**What's worth keeping: one step per chord on the input side.** The LSTM currently reads 256 tokens per window, four per time step, and nothing tells it which voice a token belongs to. Combining each time step's four voice embeddings into one vector would give it 64 steps per window, one per chord. That makes the sequence 4 times shorter, makes the voices explicit, and keeps the outputs the same.

**Evidence:**

- Boulanger-Lewandowski et al. (2012) explain that notes sounding together form correlated patterns that a standard multi-class RNN output can't conveniently describe without listing every configuration. They model each time step's notes jointly instead (RNN-RBM, RNN-NADE), which is what the chained heads here do.
- JamBot (Brunner et al., 2017) does predict chords as tokens, but at a coarser level: it uses a chord progression to guide a second network that plays the actual notes. Its chord embeddings learned the circle of fifths.
- BachBot (Liang et al., 2017), whose chorales listeners could barely tell from Bach's, uses a sequential encoding with a softmax over a small symbol vocabulary rather than one token per full chord.

**A middle ground.** Predict a coarse chord label (root and quality, or the set of pitch classes, which is a much smaller vocabulary) as an extra output or input, alongside the four voices.

## 3. Note lengths

**Question.** Everything is on a sixteenth-note grid. Is there value in encoding note lengths as well, or instead?

**What the data shows** (all 229 training chorales):

- 78% of voice-steps repeat the previous step, so most predictions are "this note continues". Each note or rest takes about 4.5 grid tokens on average.
- Lengths are simple: quarter notes 41% of notes and rests, eighths 35%, halves 11%. Only 2.6% have an odd length in sixteenths. There are 32 distinct lengths.
- The CSVs store only a pitch per step, so two repeated quarter-note Cs look the same as one half-note C. That information is already gone, whatever the encoding.
- Most chorale lengths aren't a whole number of bars (148 of 229 are 4 sixteenths over), which suggests pickups. Step 0 may not be a downbeat.

**Instead of the grid: probably not.** With four voices, notes change at different times, so a duration stream has no "chord at this moment". The output heads depend on that, because they choose the four notes of one time step together. The strongest Bach-chorale models (DeepBach, BachBot, Coconet) all use a sixteenth-note grid.

**As well as the grid: yes.**

1. **Time since each voice's note started**, as an extra input per voice. Fradet et al. (ISMIR 2023) found that with implicit durations, autoregressive models can lose track of notes still sounding and hold them too long, and that explicit duration information works better for generation.
2. **Position in the beat** (step mod 4), as an extra input. DeepBach supplies exactly this on the same grid, and REMI (Pop Music Transformer) adds bar and position tokens because models otherwise struggle to keep a steady beat. Position within the bar would need the pickup checked first.
3. **A "hold" output**, as in DeepBach: each head predicts "hold" or a new pitch, so "keep going" is learned once rather than per pitch. In this data, "hold" is the same as an interval of 0, so it overlaps with idea 1.

**Experiment to try.** Combine with the one-step-per-chord input from idea 2: each of the 64 steps gets the four voice embeddings, each voice's elapsed length and the beat position. The targets don't change, so results stay comparable.

## Sources

- [Witten & Conklin, Multiple Viewpoint Systems for Music Prediction](https://researchcommons.waikato.ac.nz/entities/publication/bfc597ad-fe42-46ed-976e-50a74938a45e)
- [Whorley et al., multiple viewpoints for four-part harmony](https://eprints-gro.gold.ac.uk/9795/1/whorley-et-al.pdf)
- [Lattner, Grachten & Widmer, Learning Transposition-Invariant Interval Features (ISMIR 2018)](https://arxiv.org/pdf/1806.08236)
- [A Predictive Model for Music Based on Learned Interval Representations (ISMIR 2018)](https://arxiv.org/pdf/1806.08686)
- [Johnson, Generating Polyphonic Music Using Tied Parallel Networks](https://www.cs.hmc.edu/~ddjohnson/tied-parallel/johnson2017tiedparallel.pdf)
- [BEAT: Tokenizing and Generating Symbolic Music by Uniform Temporal Steps](https://arxiv.org/pdf/2604.19532)
- [Evaluating Interval-based Tokenization for Pitch Representation in Symbolic Music Analysis](https://arxiv.org/pdf/2501.04630)
- [Boulanger-Lewandowski, Bengio & Vincent, Modeling Temporal Dependencies in High-Dimensional Sequences (ICML 2012)](https://arxiv.org/pdf/1206.6392)
- [Brunner et al., JamBot: Music Theory Aware Chord Based Generation of Polyphonic Music with LSTMs](https://arxiv.org/pdf/1711.07682)
- [Liang et al., Automatic Stylistic Composition of Bach Chorales with Deep LSTM (ISMIR 2017)](https://archives.ismir.net/ismir2017/paper/000156.pdf)
- [Fradet et al., Impact of time and note duration tokenizations on deep learning symbolic music modeling (ISMIR 2023)](https://archives.ismir.net/ismir2023/paper/000009.pdf)
- [Hadjeres, Pachet & Nielsen, DeepBach: a Steerable Model for Bach Chorales Generation](https://arxiv.org/pdf/1612.01010)
- [Huang & Yang, Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions](https://arxiv.org/pdf/2002.00212v3.pdf)
