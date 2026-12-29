# RVC Trainer

Trains RVC v2 voices, fast. Give it recordings of one person and you get a `.pth` and an `.index` that open in RVC, Applio and [Runo](https://github.com/HoppouAI/Runo).

- One command from raw recordings to a finished voice.
- About 90 ms a step on an RTX 3080 with 8 clips a step at 40k. Applio takes 275 ms on the same card with the same settings. A Tesla V100 takes about 124 ms.
- Stops by itself when the voice is not getting better, or when it starts to memorize your recordings.
- Picks the sample rate for you by listening to how high your recordings really go.
- Can be stopped at any time and goes on where it left off.
- Prints its progress as JSON lines, so other apps can run it.

No user interface, and it does not convert audio. If you want buttons, use Runo.

Only train a voice when the person it belongs to is okay with it.

## Install

You need an NVIDIA card with 6 GB of memory or more, a current driver and [uv](https://docs.astral.sh/uv/). Windows or Linux. Tested on an RTX 3080 on Windows and a Tesla V100 on Linux.

```
git clone https://github.com/HoppouAI/rvc-trainer
cd rvc-trainer
uv sync --extra cu130
```

Use `cu126` instead for cards older than the RTX 20 series and for the Tesla V100.

## Pretrained models

Every voice starts from a pretrained model, stored as one `.gguf` with both networks in it. Original, TITAN Medium and Ov2Super are ready to download from [Runo-Models](https://huggingface.co/HoppouAI/Runo-Models/tree/main/rvc):

```
hf download HoppouAI/Runo-Models --include "rvc/rvc-base-original-*" --local-dir models
```

Put the ones you want into one folder and pass it with `--pretrained-folder`. `rvc-trainer pretrained` lists what is there.

To turn a `G` and `D` pair of your own into one:

```
uv run --no-sync python scripts/make_base.py G.pth D.pth rvc-base-mine-40k.gguf --rate 40000 --key mine --name "My model" --author "Me" --license mit --source https://example.com
```

## Train a voice

```
uv run --no-sync rvc-trainer train path/to/recordings --name "My voice" --work path/to/work --pretrained-folder path/to/pretrained
```

Files and folders both work, in most audio formats. 5 to 10 minutes of one person is a good start. Take music, echo and other voices out first. The voice ends up in the `voice` folder inside the work folder.

| Preset | Most steps | Stops after this many steps without getting better |
|---|---|---|
| `quick` | 1500 | 600 |
| `balanced` (default) | 3000 | 1200 |
| `best` | 6000 | 2400 |

`--pretrained original|titan|ov2super` picks the model to start from, `--rate 32k|40k|48k` overrides the sample rate and `--no-early-stop` runs every step. `rvc-trainer train --help` has the rest.

Create a file called `STOP` in the work folder or press Ctrl+C to stop, you still get the best voice so far. Run the same command again to go on.

## How it decides to stop

About a tenth of your clips are never trained on. Every 100 steps the voice rebuilds them and the trainer measures how far off they sound. It also checks whether the discriminator can tell your training clips from the ones it never saw. When it can, the voice is memorizing, and the trainer gets less patient.

With under about 32 clips there is nothing to hold back, so it goes by the training loss instead.

It is a measurement and not a pair of ears.

## For apps

Same JSON events as [HSVC Trainer](https://github.com/HoppouAI/hsvc-trainer#for-apps). What is different here:

| Event | Extra |
|---|---|
| `dataset` | `rate`, `auto_rate`, `pretrained` |
| `eval` | `memorizing` (0 is good, 1 means it knows your clips by heart), `seen_score`, `patience` |
| `result` | `voice_index`. With `--zip` both files come as one zip in `voice_pth` |
| `error` | `no_pretrained` (exit code 23) when the model or its sample rate is missing |

`--stdin-control` stops the run when the line `stop` comes in.

## Credits

Based on RVC, Applio and HSVC. The full list with licenses is in [NOTICE.md](NOTICE.md). The code is [MIT](LICENSE).
