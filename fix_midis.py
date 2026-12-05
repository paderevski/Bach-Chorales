#!/usr/bin/env python3
"""Repair chorale MIDI files written by the old quartet_to_midi, and re-render their WAVs.

The old code sent every voice's program_change to channel 0, so the soprano played
as a contrabass and the other three voices fell back to piano. It also wrote stray
note_off events for note 0. This script, for each .mid file that needs it:

  * moves each track's program_change onto the channel that track's notes use
  * drops the note-0 note_offs (their time is carried over to the next event)
  * adds a tempo / time-signature track and SATB track names
  * re-renders the .wav next to it with fluidsynth, if fluidsynth and a soundfont exist

Files that are already correct are skipped, so it is safe to run repeatedly
(e.g. while another machine is still generating). Files modified in the last
--min-age seconds are skipped too, in case they are still being written.

--force processes every file even if it looks correct: use it to change the
instruments of files that are already fixed (with --programs), or to re-render
all the WAVs.

Only the standard library is needed.

Usage:
  python3 fix_midis.py [DIR] [--soundfont font.sf2] [--programs 40 41 42 43]
                       [--tempo 120] [--min-age 30] [--no-wav] [--dry-run] [--force]
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import time

VOICE_NAMES = ["Soprano", "Alto", "Tenor", "Bass"]


# ---------------------------------------------------------------- MIDI reading/writing

def read_varlen(data, pos):
    value = 0
    while True:
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, pos


def write_varlen(value):
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def parse_track(data):
    """Return a list of [delta, raw_event_bytes] with running status expanded."""
    events = []
    pos = 0
    status = None
    while pos < len(data):
        delta, pos = read_varlen(data, pos)
        b = data[pos]
        if b == 0xFF:  # meta
            start = pos
            length, pos = read_varlen(data, pos + 2)
            pos += length
            events.append([delta, data[start:pos]])
        elif b in (0xF0, 0xF7):  # sysex
            start = pos
            length, pos = read_varlen(data, pos + 1)
            pos += length
            events.append([delta, data[start:pos]])
        else:
            if b & 0x80:
                status = b
                pos += 1
            if status is None:
                raise ValueError("running status with no previous status byte")
            nbytes = 1 if (status & 0xF0) in (0xC0, 0xD0) else 2
            events.append([delta, bytes([status]) + data[pos:pos + nbytes]])
            pos += nbytes
    return events


def read_midi(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    hlen = struct.unpack(">I", data[4:8])[0]
    fmt, ntracks, division = struct.unpack(">HHH", data[8:14])
    pos = 8 + hlen
    tracks = []
    while pos < len(data) and len(tracks) < ntracks:
        tag, length = data[pos:pos + 4], struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        if tag == b"MTrk":
            tracks.append(parse_track(data[pos:pos + length]))
        pos += length
    return fmt, division, tracks


def write_midi(path, division, tracks):
    out = bytearray(b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), division))
    for events in tracks:
        body = bytearray()
        for delta, raw in events:
            body += write_varlen(delta) + raw
        out += b"MTrk" + struct.pack(">I", len(body)) + body
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, path)  # atomic: never leaves a half-written file


def meta(kind, payload):
    return bytes([0xFF, kind]) + write_varlen(len(payload)) + payload


# ---------------------------------------------------------------- the repair

def is_note0_off(raw):
    kind = raw[0] & 0xF0
    return len(raw) == 3 and raw[1] == 0 and (kind == 0x80 or (kind == 0x90 and raw[2] == 0))


def note_channel(events):
    for _, raw in events:
        if raw[0] < 0xF0 and (raw[0] & 0xF0) in (0x80, 0x90) and not is_note0_off(raw):
            return raw[0] & 0x0F
    return None


def needs_fix(tracks):
    for events in tracks:
        ch = note_channel(events)
        for _, raw in events:
            if raw[0] < 0xF0 and is_note0_off(raw):
                return True
            if ch is not None and (raw[0] & 0xF0) == 0xC0 and (raw[0] & 0x0F) != ch:
                return True
    return False


def has_meta(tracks, kind):
    return any(raw[0] == 0xFF and raw[1] == kind for events in tracks for _, raw in events)


def repair(tracks, programs, tempo_bpm):
    voice_tracks = [t for t in tracks if note_channel(t) is not None]
    new_tracks = []
    if not has_meta(tracks, 0x51):  # no tempo anywhere: add a conductor track
        new_tracks.append([
            [0, meta(0x51, (round(60_000_000 / tempo_bpm)).to_bytes(3, "big"))],
            [0, meta(0x58, bytes([4, 2, 24, 8]))],  # 4/4
            [0, meta(0x2F, b"")],
        ])
    for events in tracks:
        ch = note_channel(events)
        if ch is None:
            # keep tracks without notes (e.g. an existing conductor track) as they are
            if any(raw[0] == 0xFF and raw[1] == 0x51 for _, raw in events):
                new_tracks.insert(0, events)
            continue
        voice = voice_tracks.index(events)
        fixed = []
        if len(voice_tracks) == 4 and not any(raw[0] == 0xFF and raw[1] == 0x03 for _, raw in events):
            fixed.append([0, meta(0x03, VOICE_NAMES[voice].encode())])
        carry = 0
        saw_program = False
        for delta, raw in events:
            delta += carry
            carry = 0
            if raw[0] < 0xF0 and is_note0_off(raw):
                carry = delta  # drop it, keep its time
                continue
            if raw[0] < 0xF0 and (raw[0] & 0xF0) == 0xC0:
                program = programs[voice % len(programs)] if programs else raw[1]
                raw = bytes([0xC0 | ch, program])
                saw_program = True
            fixed.append([delta, raw])
        if not saw_program and programs:
            fixed.insert(0, [0, bytes([0xC0 | ch, programs[voice % len(programs)]])])
        if not (fixed and fixed[-1][1][:2] == b"\xff\x2f"):
            fixed.append([carry, meta(0x2F, b"")])
        new_tracks.append(fixed)
    return new_tracks


# ---------------------------------------------------------------- driver

def render(mid, wav, soundfont):
    tmp = wav + ".tmp.wav"
    r = subprocess.run(["fluidsynth", "-ni", "-F", tmp, "-r", "44100", soundfont, mid],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        print(f"    fluidsynth failed: {r.stderr.strip()[:200]}")
        return False
    os.replace(tmp, wav)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?", default="generated_songs")
    ap.add_argument("--soundfont", default="font.sf2")
    ap.add_argument("--programs", type=int, nargs="+", default=[40, 41, 42, 43],
                    help="GM program per voice, S A T B (default: violin viola cello contrabass)")
    ap.add_argument("--tempo", type=float, default=120)
    ap.add_argument("--min-age", type=float, default=30,
                    help="skip files modified less than this many seconds ago")
    ap.add_argument("--no-wav", action="store_true", help="don't re-render WAVs")
    ap.add_argument("--dry-run", action="store_true", help="only report what would change")
    ap.add_argument("--force", action="store_true",
                    help="rewrite and re-render every file, even ones that already look correct")
    args = ap.parse_args()

    can_render = not args.no_wav and shutil.which("fluidsynth") and os.path.exists(args.soundfont)
    if not args.no_wav and not can_render:
        print(f"note: fluidsynth or soundfont '{args.soundfont}' not found; WAVs will not be re-rendered")

    files = sorted(f for f in os.listdir(args.directory) if f.lower().endswith(".mid"))
    fixed = skipped = recent = failed = 0
    for name in files:
        path = os.path.join(args.directory, name)
        if time.time() - os.path.getmtime(path) < args.min_age:
            recent += 1
            continue
        try:
            fmt, division, tracks = read_midi(path)
        except Exception as e:
            print(f"  {name}: could not read ({e})")
            failed += 1
            continue
        if division & 0x8000 or not (args.force or needs_fix(tracks)):
            skipped += 1
            continue
        print(f"  {name}: {'fixing' if needs_fix(tracks) else 'forcing'}")
        fixed += 1
        if args.dry_run:
            continue
        write_midi(path, division, repair(tracks, args.programs, args.tempo))
        if can_render:
            render(path, os.path.splitext(path)[0] + ".wav", args.soundfont)

    verb = "would fix" if args.dry_run else "fixed"
    print(f"{verb} {fixed}, already OK {skipped}, too recent {recent}, unreadable {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
