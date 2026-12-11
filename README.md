# randbats-bot

A self-play reinforcement-learning agent for Pokémon Showdown's **Gen 9 Random Battles**.

The project has three parts:

- **psjax** ([simulator/](simulator/)) is a pure-JAX port of Showdown's Gen 9 singles battle engine. It steps thousands of battles at once on a GPU.
- **GameNetwork** ([model/](model/)) is a transformer that reads one player's fog-of-war view of a battle. It outputs a policy over the legal actions, a win probability, and "belief" guesses about the opponent's hidden moves, item, ability and Tera type.
- **PPO self-play** ([model/train.py](model/train.py)) trains it. The scripts in [play_showdown/](play_showdown/) test the result against random play, against [Foul Play](https://github.com/pmariglia/foul-play) (an open-source search bot), against you on a local server, or online.

This guide takes you from a fresh clone to a trained network and a measured win rate.

## Repository layout

| Path | What it is |
|---|---|
| [simulator/](simulator/) | psjax, installed as a Python package. Its [README](simulator/README.md) covers the engine, its tests and its known deviations from Showdown. The compiled game data and team pool are committed under `simulator/data/`. |
| [simulator/tools/](simulator/tools/) | Node.js tools: Pokémon Showdown itself (after `npm install`), data dumpers, and the cross-checks against Showdown. Foul Play is cloned here for evaluation. |
| [model/config.py](model/config.py) | Network sizes, including the transformer depth. |
| [model/architechture.py](model/architechture.py) | `GameNetwork`. |
| [model/game_inputs.py](model/game_inputs.py) | Turns a psjax state into one player's observation. |
| [model/train.py](model/train.py) | PPO self-play training. |
| [play_showdown/play.py](play_showdown/play.py) | Plays a checkpoint on a local Showdown server, either against random play or against you. |
| [play_showdown/vs_foulplay.py](play_showdown/vs_foulplay.py) | Plays a snapshot against Foul Play and reports the score. |
| [play_showdown/play_online.py](play_showdown/play_online.py) | Plays a checkpoint on play.pokemonshowdown.com. |
| [play_showdown/search.py](play_showdown/search.py) | Optional decision-time search (determinized pUCT) guided by the network. |
| [figures/plot_foulplay.py](figures/plot_foulplay.py) | Plots each run's win rate against Foul Play. |
| `runs/selfplay/` | Our runs: their configs, training logs and Foul Play scores. |

## 1. Install

You need **Python 3.11 or newer**. Training is meant for an NVIDIA GPU, though everything below also runs on a CPU, just slowly. Our runs used one A100.

```bash
git clone https://github.com/Euphonia1/randbats-bot.git
cd randbats-bot
python -m venv .venv && source .venv/bin/activate    # or a conda env
```

**For GPU training**, install CUDA builds of PyTorch and JAX *first*. The plain PyPI packages are CPU-only (JAX) or may not match your CUDA (PyTorch).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick your CUDA tag at pytorch.org
pip install -U "jax[cuda12]"
```

Then install everything else, including psjax in editable mode:

```bash
pip install -r requirements.txt
```

JAX compiles the battle engine the first time it sees each batch shape, which takes tens of seconds. A compilation cache makes later starts faster:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
```

**Node.js** is only needed for testing on a Showdown server (section 3), not for training. With Node 22 (the version we use) on your PATH:

```bash
cd simulator/tools && npm install && cd ../..        # installs pokemon-showdown 0.11
```

To check the simulator, run its test suite (about 2,600 tests):

```bash
cd simulator && pytest -q && cd ..
```

## 2. Train

### A smoke test first

This run finishes in about 3 minutes on a CPU. It checks that everything is wired up before you spend GPU hours:

```bash
JAX_PLATFORMS=cpu python model/train.py --run-dir runs/smoke \
    --num-envs 32 --rollout-steps 16 --minibatch-size 256 \
    --iterations 4 --eval-every 2 --device cpu --precision fp32
```

You should see the parameter count, then one line per iteration and an `eval:` line every 2 iterations.

### A real run

```bash
python model/train.py --run-dir runs/my_run
```

With the defaults, each iteration plays 2,048 battles in parallel for 64 decisions each. That collects about 230k samples from the network's own side(s), followed by 4 PPO epochs. Iterations take about 35 s for 4 transformer layers, 48 s for 6 and 61 s for 8 on an A100. Our 6-layer run trained for about 3,000 iterations (about 42 hours, 0.7 billion samples).

Press **Ctrl+C** to stop. The script saves a checkpoint on the way out. To carry on from where it stopped:

```bash
python model/train.py --run-dir runs/my_run --resume
```

`--resume` reloads the run's `config.json`. Any flag you pass alongside it overrides the saved value, for example `--resume --lr 1e-5`. Without `--resume`, the script refuses to start in a directory that already holds snapshots.

### What it writes

Everything lands in the run directory:

| File | Contents |
|---|---|
| `config.json` | The settings in effect. |
| `checkpoint.pt` | Network, optimizer and progress, saved every `--save-every` iterations; `--resume` reads it. |
| `snapshots/NNNNN.pt` | The network at each evaluation (every `--eval-every` iterations). These serve as self-play opponents and as the files you test. |
| `log.jsonl` | One JSON line per iteration with every loss and timing. |
| `foulplay.jsonl`, `foulplay.log` | Foul Play results, if `--foulplay-battles` is on. |

### Reading the log

Here is a line from our 6-layer run:

```
iter  3080   706.48M samples  3610 games (length  37.2, 0 ties)  policy -0.0032  value 0.5008 (ev +0.724)  belief 1.142  entropy 0.647  zero-avoid 2.076  kl 0.0011  clip 0.011  [5.6s + 42.2s]
           eval: 0.493 against iteration 3060, 0.534 against iteration 2980
```

| Field | Meaning |
|---|---|
| `games`, `length` | Battles that ended this iteration, and their average length in turns. |
| `value` | Cross-entropy of the win-probability head. `ev` is its explained variance, which should climb above 0. |
| `belief` | Summed loss of the four belief heads. It should fall steadily. |
| `entropy`, `zero-avoid`, `kl`, `clip` | Policy entropy, the KL-to-uniform regularizer, PPO's approximate KL and the clipped fraction. |
| `[a + b]` | Seconds spent collecting battles and updating the network. |
| `eval` | Score (wins + ½ ties) of the current network against the previous snapshot, then against the newest snapshot at least `--eval-lookback` iterations old. A score above 0.5 means it beats its past self. |
| `foul play` | With `--foulplay-battles`, an extra line reports a snapshot's score against Foul Play when its background evaluation finishes. |

### Settings

`python model/train.py --help` lists every setting. Each field of `TrainConfig` in [train.py](model/train.py) is a flag of the same name, with dashes instead of underscores. The ones you are most likely to change:

| Flag | Default | Notes |
|---|---|---|
| `--num-envs` | 2048 | Battles in parallel. Lower it if you run out of GPU memory. |
| `--rollout-steps` | 64 | Decisions per battle per iteration. |
| `--minibatch-size` | 8192 | PPO minibatch. |
| `--lr` | 3e-4 | We lowered it over long runs with `--resume --lr …`. |
| `--opponent-pool` | 0.25 | Share of battles played against a past snapshot instead of the current network. |
| `--pool-window` | 10 | Draw those opponents from the newest N snapshots (0 = all). |
| `--belief-coef` | 0.1 | Weight of the belief-head loss. |
| `--iterations` | 5000 | When to stop. |
| `--foulplay-battles` | 0 | Battles against Foul Play per snapshot, run in the background (see 3.2). 200 is a good value. |
| `--device`, `--precision` | auto, bf16 | `cpu` and `fp32` for CPU runs. |

**Network size.** Depth and width are constants in [model/config.py](model/config.py), not flags. The defaults are `TRANSFORMER_LAYERS = 6`, width 256, 8 heads and feed-forward 1024, about 5.7M parameters. Edit the file before training. Keep the same values whenever you play or evaluate that checkpoint, because the scripts build the network from `config.py`. A checkpoint will not load into a network of a different size.

## 3. Test

Pass any `checkpoint.pt` or `snapshots/NNNNN.pt` to the scripts below. They run the network on the CPU by default. `vs_foulplay.py` and `play_online.py` also keep JAX on the CPU, but `play.py` does not. Prefix it with `JAX_PLATFORMS=cpu`, as below, while training is using the GPU, or JAX will claim most of the GPU's memory.

### 3.1 Against random play, and against you

[play.py](play_showdown/play.py) starts a local Showdown server (it needs the `npm install` from section 1). It logs the network in as `RandbatsBot` and plays any challenges it receives. `--vs-random N` sends N challenges from a random player and prints the score:

```bash
JAX_PLATFORMS=cpu python play_showdown/play.py --checkpoint runs/my_run/checkpoint.pt --vs-random 20 --quiet
```

A well-trained network should win close to all of them. Our 6-layer network won 10 of 10, while 4 iterations of the smoke test won 1 of 4.

To play it yourself, leave out `--vs-random`. Then:

1. Open http://localhost:8000 and pick any name.
2. Press **Find a user**, look up **RandbatsBot**, and challenge it to **[Gen 9] Random Battle**.

It reloads the checkpoint whenever training writes a new one, so you can play it while it trains. Add `--search` to have it search each decision (see 3.3) instead of playing the network's choice directly.

### 3.2 Against Foul Play (the main benchmark)

[vs_foulplay.py](play_showdown/vs_foulplay.py) plays a snapshot against [Foul Play](https://github.com/pmariglia/foul-play), a strong open-source Showdown bot that runs its own search on every decision. Foul Play needs its own Python 3.12 environment with Rust, so the script expects a separate conda env:

```bash
conda create -n foulplay --override-channels -c conda-forge python=3.12 nodejs=22 rust git
cd simulator/tools
git clone https://github.com/pmariglia/foul-play.git
~/miniconda3/envs/foulplay/bin/python -m pip install -r foul-play/requirements.txt
cd ../..
```

The script looks for that Python in a conda env named `foulplay` next to the one you run it from. Point `FOULPLAY_PYTHON` (or `--foulplay-python`) at it if yours lives elsewhere. The local Showdown server runs on that env's Node.js. Foul Play logs in through play.pokemonshowdown.com as a guest, so the machine needs internet access, even though the battles run on a local server.

```bash
python play_showdown/vs_foulplay.py runs/my_run/snapshots/01000.pt --battles 200 --greedy
```

This prints one JSON line with wins, losses and the score. Add `--out runs/my_run/foulplay.jsonl` to keep it, and `--log` to save Foul Play's own output. `--greedy` plays the network's likeliest action, as training's background evaluation does. Foul Play gets 100 ms of search per decision (`--search-time-ms`), and 8 copies of it play at once (`--processes`). On our 24-core machine, 200 battles take about 4 minutes.

**How precise is a score?** Over *n* battles the standard error is about 0.5/√n, which is ±0.035 at 200 battles. Compare runs over several snapshots, not single evaluations. For reference, our 6-layer belief network averages about 0.375 over its last ten 200-battle evaluations, and its best single evaluation was 0.455.

To score every snapshot automatically while training, add `--foulplay-battles 200` to the training command. Results appear in the training log and in `foulplay.jsonl`.

### 3.3 With search

`--search` (in `play.py` and `vs_foulplay.py`) wraps the network in a determinized pUCT search ([search.py](play_showdown/search.py)). It samples sets the opponent could have for what it has not revealed, plays the next turns out in psjax with the network guiding both sides, and picks the action that held up best. The main knobs are `--search-time` (seconds per decision), `--determinizations` and `--c-puct`. For example:

```bash
python play_showdown/vs_foulplay.py runs/my_run/snapshots/01000.pt --battles 100 --search --search-time 2.0
```

Search costs seconds per decision, so these evaluations are much slower.

### 3.4 Online

[play_online.py](play_showdown/play_online.py) logs the network in to play.pokemonshowdown.com and accepts [Gen 9] Random Battle challenges. Search is on by default here; `--no-search` turns it off.

```bash
python play_showdown/play_online.py --name SomeBotName --checkpoint runs/my_run/checkpoint.pt --accept-from YourShowdownName
```

A free name needs no password. For a registered one, put the password in `SHOWDOWN_PASSWORD` or type it when asked. `--accept-from` makes it ignore challenges from anyone else.

### 3.5 Plotting

[figures/plot_foulplay.py](figures/plot_foulplay.py) plots each run's Foul Play score against training samples and writes `figures/foulplay_by_architecture.png`. It needs `pip install matplotlib`. The runs it draws are listed in `SHOWN` at the top of the script, so add yours there.

## The runs in `runs/selfplay/`

These are the runs behind our results. Each has its `config.json`, its `log.jsonl` and its Foul Play scores. The configs show the settings as of each run's last resume, so later changes such as a lowered learning rate appear there, not the starting values. The network weights (`checkpoint.pt`, `snapshots/`) are not tracked in git.

| Run | Layers | Belief heads | Notes |
|---|---|---|---|
| `4_layers_belief`, `6_layers_item_belief`, `8_layers_belief` | 4, 6, 8 | yes | Current architecture. To load the 4- and 8-layer ones, set `TRANSFORMER_LAYERS` to match. |
| `4_layers`, `6_layers`, `8_layers` | 4, 6, 8 | no | Trained before the belief heads were added (commit `59805bc`). Their weights do not load into the current `GameNetwork`. Use an earlier commit to play them. |

## Troubleshooting

- **First iterations are slow, or the script sits at startup.** That is JAX compiling. Set `JAX_COMPILATION_CACHE_DIR` so it only happens once per batch shape.
- **Out of GPU memory.** Lower `--num-envs` or `--minibatch-size`. The training script already stops JAX from grabbing most of the GPU up front, so PyTorch can share it.
- **`Pokemon Showdown is not installed`** or **`Node.js is not on the PATH`.** Run `npm install` in `simulator/tools` with Node on your PATH. Inside a conda env, the `foulplay` env's `bin/` folder provides Node.
- **`something is already listening on port 8000`.** Another server is running: pass `--port`, or `--no-server` to use the running one.
- **`Missing key(s) in state_dict` when loading a checkpoint.** The values in `model/config.py`, or the code version, do not match the ones the checkpoint was trained with.
