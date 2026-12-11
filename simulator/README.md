# psjax — Pokémon Showdown's battle engine in JAX

A reimplementation of [Pokémon Showdown](https://github.com/smogon/pokemon-showdown)'s
Generation 9 singles battle engine in pure JAX, for **Gen 9 Random Battles**. A
battle is a `BattleState` pytree of fixed-shape arrays and a step is a function
from one state to the next, so battles jit, batch with `vmap` and roll out with
`lax.scan` without leaving the device. Teams come from Showdown's own generator.

This is the simulator the bot in this repository trains in: `model/` encodes
its fog-of-war state, and `play_showdown/` rebuilds the same state from live
Showdown battles.

The development history (every bug the Showdown harnesses caught, and how the
engine's speed was measured and recovered) is in [NOTES.md](NOTES.md).

## Setup

```bash
cd simulator
pip install -e '.[dev]'     # the repo's requirements.txt already installs it editable
pytest -q                   # ~2,600 tests, against the Showdown results in data/
```

The compiled game data, the team pool and the Showdown results the tests
compare against are all committed under `data/`, so that is all it takes to use
the engine or run the tests. Node.js and Showdown itself (`cd tools && npm
install`) are only needed to regenerate them; see [Verification](#verification).

The first call at each batch shape compiles for roughly 15–25 s. JAX's
persistent cache lets later processes load the executable in about a second:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
```

## Use

```python
import jax
from psjax.env import BattleEnv

env = BattleEnv()
key, k = jax.random.split(jax.random.PRNGKey(0))
state = env.reset(k)

for _ in range(500):                                # always cap a battle: see Known deviations
    key, k = jax.random.split(key)
    actions = env.sample_actions(state, k)          # [2] ints; your policy goes here
    state, obs, rewards, done = env.step(state, actions)
    if done:
        break
```

- `env.legal_actions(state)` is a `[2, 14]` bool mask, one row per player.
- `obs` is `[2, 568]` floats, each row one player's full-information view.
- `rewards` is `[2]`: +1 to the winner and −1 to the loser on the step the
  battle ends, 0 otherwise, and 0 to both for a tie.
- A finished battle absorbs further steps unchanged.

Actions are one integer per player:

| Value | Meaning |
| --- | --- |
| `0..3` | use the move in that slot |
| `4..7` | terastallize, then use move `n - 4` |
| `8..13` | switch to team slot `n - 8` |

### Decision points

A step is one decision point, which is not always a whole turn. Three things
take a Pokémon off the field, and they behave differently:

| | the replacement arrives | who picks |
| --- | --- | --- |
| Fainting | after the turn finishes, residuals and all | the player |
| Self-switch (U-turn, Parting Shot) | mid-turn, before the opponent's move | the player |
| Phazing (Whirlwind, Dragon Tail) | mid-turn, immediately | random |

A self-switch makes the player choose *during* the turn, so the turn suspends
with the opponent's locked-in move held in `pending_side` / `pending_action`,
the mask offers that player only switches, and the held move runs against
whoever comes in.
Phazing needs no decision, so it is settled inline.

### Batches

```python
from psjax.env import BattleEnv, rollout_batch

env = BattleEnv()
states = env.reset_batch(jax.random.split(key, 1024))           # 1024 battles
states, obs, rewards, done = env.step_batch(states, actions)    # actions: [1024, 2]

# play them all out under uniformly random legal actions
final, rewards = rollout_batch(env, states, jax.random.split(key2, 1024), max_steps=500)
```

Batched results are bit-identical to stepping each battle on its own
(`tests/test_batching.py` checks this field by field). A batch does not stay in
step, though: a replacement prompt opens in some battles and not others, and
each battle decodes its action against its own phase. So:

- **Take the mask per battle.** The same integer can be a move in one battle and
  a replacement in the next.
- **Turn counters drift apart.** Answering a prompt is a decision point but not
  a turn, and episodes end per battle.

## Fog of war

`BattleEnv` sees everything, which suits self-play but not a policy that will
face a real opponent. `psjax.fog.FogOfWarEnv` has the same API and shows each
player only what Showdown would:

```python
from psjax.fog import FogOfWarEnv

env = FogOfWarEnv()
fs = env.reset(key)                        # a FogState, not a BattleState
fs, obs, rewards, done = env.step(fs, actions)
```

What it hides from each player about the other:

- **Moves** until each is used, and then in the order they were used rather
  than their slot in the set (`revealed_moves`, `move_order`).
- **Exact HP**, given as a whole percent over 100, which also hides the total.
- **How long a sleep has left.** Only how long it has lasted shows
  (`sleep_attempts`, and `rest_sleep` for Rest).
- **Light Clay.** Screens look like five-turn screens until the five turns are
  up (`clay_screens`).
- **Illusion.** Until the holder takes a damaging hit, the opponent sees the
  disguise's typing, and the log shows the disguise.

It deliberately leaves the bench Pokémon's HP and status alone: one that has
never been on the field is at full HP with no status by construction, so
masking it would hide nothing. The fainted count is public in Showdown too. The
one approximation left in place is that the opponent's effective Speed is
exact, where a real player infers it from turn order.

`FogState.history` is the public battle log: the last 32 (`HISTORY_LEN`) moves
used and switch-ins by both sides, oldest first, each a row of (side, team
slot, species shown, move or −1 for a switch-in, turn). The engine writes these
events to `BattleState.events` as they happen, because before-and-after states
lose the order within a turn, and that order is how a player tells who moved
first.

The flat observation keeps its layout under fog, so a policy trained under fog
loads against the plain environment. The bot's encoder (`model/game_inputs.py`)
reads the `FogState` directly rather than this vector.

## Teams

Teams come from Showdown's own generator, not a reimplementation of it.
`Teams.generate('gen9randombattle')` is thousands of lines of sequential logic
that cannot be a traced computation, and it only has to run before a battle
starts. `data/team_pool.npz` holds 50,000 of its teams, and `reset` samples
from them, so items, movesets, abilities and Tera types are exact. To rebuild
the pool, for instance after a Showdown update:

```bash
node tools/dump_teams.js 50000 > data/team_pool.jsonl
python tools/build_team_pool.py data/team_pool.jsonl     # -> data/team_pool.npz
```

`build_team_pool.py` reports anything the engine cannot represent rather than
zeroing it, and at present nothing is dropped. The pool is kept out of
`GameData` on purpose: the engine closes over its data as a compile-time
constant, so folding the pool in would embed it in every compiled module.
`new_battle(key, data, pool=False)` forces the older procedural generator.

## How it is built

Showdown expresses most game logic as arbitrary JavaScript callbacks, which
cannot cross into JAX. Rather than reimplement mechanics from a wiki:

1. **Extract the real data.** `tools/dump_data.js` loads the `pokemon-showdown`
   npm package and dumps every declarative field of its moves, species,
   abilities, items and Random Battle sets, plus the *names* of the callbacks
   each entry defines, so the builder knows what behaviour is unaccounted for.
2. **Compile it to flat arrays.** `psjax/build.py` turns that JSON into
   `data/gen9.npz`, integer columns only. At runtime there are no dicts,
   strings or Python branches on game data, only array indexing.
3. **Port the callbacks by hand.** Each one supported is transcribed from
   Showdown's source, integer rounding included.
4. **Check against Showdown itself**, as below.

## Verification

Two differential harnesses run scenarios inside a real Showdown battle and
record the result, which the tests then have to reproduce:

- **2,187 damage checks** (`tools/showdown_damage.js`), each over all 16 damage
  rolls: 118 hand-written scenarios that probe specific mechanics (crits,
  weather, screens, Tera, Unaware, the Ruin abilities, Stellar moves, ...), a
  sweep of all 269 damaging moves in the Random Battle pool, and a sweep that
  puts every wired ability on the attacker and on the defender in four contexts
  (1,800 cases), so an ability that fires when it should not shows up too.
- **214 effect checks** (`tools/showdown_effects.js`), one real battle each over
  one turn or several, comparing the fields the scenario is about: status,
  boosts, hazards, residual chip and healing, item swaps, switch-in abilities.
  Showdown's RNG is pinned and psjax's is not, so each scenario runs under
  several keys and psjax's most common outcome must be Showdown's. A `force`
  flag wins every chance roll in both engines where that is not enough.

The rest of the suite checks what the harnesses cannot see: battles end with a
consistent winner, values stay in range, rewards are zero-sum and paid once,
batched and sequential steps agree, and the action mask, reverting on
switch-out, fog of war and Illusion behave as in Showdown.

**Whole battles in lockstep.** `tools/showdown_lockstep.js` plays complete
Random Battles in Showdown, with its own teams and random legal choices, and
records every decision. `tools/lockstep.py` replays them in psjax and compares
the full state after each one. The two engines draw random numbers in different
orders, so every random word is pinned to one constant in both, which turns
each roll into a fixed threshold, and each game is played under nine such
constants. Where only values differ, psjax is resynced to Showdown and the game
goes on, so one bug does not hide the next. On the latest run, 2,700 games
(about 142,000 decisions), 99.999% of decisions matched exactly, and every
difference left is a known one.

To regenerate the data and the Showdown results, after a Showdown update or a
new case:

```bash
cd tools && npm install && cd ..
node tools/dump_data.js && python -m psjax.build    # Showdown -> data/gen9_raw.json -> data/gen9.npz
node tools/showdown_damage.js tools/damage_cases.json data/damage_truth.json
python tools/move_sweep.py > tools/move_sweep_cases.json
node tools/showdown_damage.js tools/move_sweep_cases.json data/move_sweep_truth.json
python tools/ability_sweep.py > tools/ability_sweep_cases.json
node tools/showdown_damage.js tools/ability_sweep_cases.json data/ability_sweep_truth.json
python tools/effect_cases.py > tools/effect_cases.json
node tools/showdown_effects.js tools/effect_cases.json data/effect_truth.json
pytest -q

node tools/showdown_lockstep.js 100 lockstep.json   # 100 games x 9 pinned words
python tools/lockstep.py lockstep.json report.json  # each differing decision, with Showdown's log
```

## Performance

Last measured on an RTX 4070 under WSL2, after the final moves and abilities
were modelled. A step is action sampling plus `env.step`. Complete games are
counted with finished battles replaced every 16 steps and stalemates cut at 500
turns, the rate an RL actor loop sees:

| battles in flight | step | complete games/s |
| --- | --- | --- |
| 1,024 | 3.09 ms | |
| 4,096 | 3.15 ms | |
| 16,384 | 2.75 ms | 66,900 |
| 65,536 | 9.25 ms | 95,700 |
| 262,144 | 49.1 ms | 69,700 |

Compilation took 18–20 s at every batch size. Up to about 16k battles a step is
bound by kernel launches and costs the same whatever the batch; past that it is
bound by memory traffic, and throughput peaks around 65k battles in flight. The
lockstep fixes since were measured on the CPU only, where they left the step
slightly faster.

On the CPU, one `vmap` over a large batch keeps only about half the cores busy.
Splitting the batch across Python threads uses the rest, because JAX releases
the GIL while XLA runs: `python tools/psjax_bench.py --shards 8 8192` was 1.9x
the throughput of a single `vmap` on an 8-core M1. `tools/showdown_bench.js`
runs the same benchmark on Showdown's engine.

### Keeping it fast

The compiled step is one enormous basic block, and each of these rules exists
because breaking it once cost several times the step time or the compile time.
`psjax/__init__.py` explains each one, and NOTES.md has the measurements.

- Run the large pieces (`run_action`, `switch_to`) from a `lax.fori_loop`, not a
  Python loop over the players, so the graph holds one copy of each.
- Write state with `state.set_at`, never `.at[i].set` with a traced index: each
  scatter is a GPU kernel of its own.
- No `lax.cond` or `lax.switch` on a batched value; use `state.select_state`.
  Batched, they broadcast every table their branches read to the whole batch.
- Draw randomness in bulk (`mechanics.random_words`), not with a `jax.random`
  call per decision.
- No `//` on signed integers (`stats.floordiv`, and shifts for Showdown's
  4096ths).
- Put `state.barrier` on values at the end of long elementwise chains (whether a
  move connected, its damage) so their readers do not recompute them. Barrier
  those values, not the whole state.
- Keep per-hit work small: `calc_damage` takes per-hit deltas rather than a
  rebuilt defender, and Technician reads the unscaled power
  (`technician_power`).
- Keep `rollout_batch` under `jax.jit`. A bare `vmap` of its scan recompiles
  the whole rollout on every call.

To find a regression, compare HLO size (`jax.jit(f).lower(...).as_text()`)
before compile times, and when operation counts do not explain a slowdown,
charge profiler time to source lines.

## State of the implementation

`python -m psjax.coverage` prints the current numbers. As of Showdown v0.11.11:

- **Moves.** All 349 moves in the Random Battle movepool are modelled. Every
  damaging one is checked by the sweep, and every one with a special effect by
  at least one Showdown scenario.
- **Abilities.** All 203 Random Battle abilities are accounted for: 200 are
  wired to behaviour, and three are passive by nature, with the reason for each
  in the coverage report (Multitype, Frisk, Power Spot).
- **Items.** 127, including all 33 the Random Battle generator assigns. Berries
  are eaten when their trigger is met, because Harvest, Cud Chew, Cheek Pouch,
  Unnerve, Bug Bite and Stuff Cheeks all turn on it.

### How the harder mechanics are modelled

- **Formes.** A forme change (Relic Song, Shields Down, Hunger Switch, Gulp
  Missile, Disguise, Ice Face, Zero to Hero, Tera Shift, Terapagos's Stellar
  Form) rewrites species, types and stats. Stats are rebuilt from the new
  forme's base stats and the set's spread, which `teams.finish_teams` infers
  from the stats themselves: Showdown's generator only ever zeroes Attack (for
  special sets) or Speed (for Trick Room sets). That inference reproduces all
  300,000 Pokémon in the team pool exactly. A permanent change also becomes
  what the Pokémon reverts to.
- **Switching out** undoes what does not survive leaving the field, as
  Showdown's `clearVolatile` does: Transform (the Pokémon's own moves and PP are
  kept aside meanwhile), battle formes, Trace's ability, Protean's and Burn Up's
  typing. Baton Pass and Shed Tail hand over what they pass through
  `pass_mode`, and party order is tracked for Illusion.
- **Slot conditions.** Future Sight and Doom Desire remember the move and the
  team slot of their user and are calculated at the end of the turn they land,
  with that Pokémon's stats even from the bench. Wish remembers its HP.
- **The action mask** enforces Disable, Encore, Taunt, Torment, a charging
  move's lock, and trapping (Shadow Tag, Arena Trap, Magnet Pull, binding moves,
  Ingrain; not on Ghost types, and never against a forced replacement).
- **Mold Breaker** and its kin, including moves like Sunsteel Strike, ignore a
  target's *breakable* ability for the move. An ability that cures its own
  status on the next Update (Insomnia, Limber, ...) still wins in the end, as in
  Showdown.

### Known deviations

- **Singles only.** No doubles targeting, spread damage or ally effects.
- **No Endless Battle Clause**, so a stalemate never resolves itself: anything
  driving the engine needs a step cap, and an RL loop needs one that ends the
  episode. `rollout_batch` takes it as `max_steps`. Under random play about 0.5%
  of battles have not ended after 1,000 steps; the shape is always a stall core,
  such as Toxapex (Recover, and immune to Toxic) against Umbreon (Wish,
  Protect).
- **Dancer copies status dances only.** A damaging dance (Fiery Dance, Aqua
  Step, Revelation Dance, Petal Dance) would need the whole move engine run a
  second time every turn, roughly doubling its cost for an ability on 0.4% of
  sets.
- **Charge moves have no invulnerable turn.** Solar Beam and Meteor Beam, the
  only charge moves the format rolls, charge and fire as in Showdown; Fly, Dig
  and friends would charge but not vanish.
- **Multi-hit moves** assume each earlier hit reached the Pokémon when applying
  the per-hit Defense changes, burns, berries and terrain, which is exact
  without a Substitute.
- **Two volatiles end earlier than in Showdown**, where they end at the
  residuals: a binding move's hold once the binder has left (inert by then in
  both), and a two-turn move's charge after its second turn. This shows only at
  a decision mid-turn.
- **Magic Bounce** reuses the original move's accuracy roll for the reflected
  one.
- **A resist berry** halves every hit of a multi-hit move rather than only the
  first. No Random Battle set holds one.
- **Mirror Armor and Flower Veil** are not bypassed by Mold Breaker.
- **Cosmetic formes are folded into their base.** Florges-Blue, the Sawsbuck
  seasons and Alcremie's creams are indexed as the base species, which they
  match in every mechanical property.
- **Happiness is fixed at 255**, pinning Return at 102 BP and Frustration at 1.
- No Dynamax, Z-moves or Mega Evolution, none of which exist in Gen 9 singles.

## Layout

| Path | What it is |
| --- | --- |
| `psjax/build.py` | `data/gen9_raw.json` → `data/gen9.npz` and `data/gen9_index.json` (names to ids) |
| `psjax/data.py` | loads the compiled tables as `GameData`, and the name lookups |
| `psjax/consts.py` | enums shared by the builder and the engine |
| `psjax/state.py` | `BattleState`, and the select-based writes (`set_at`, `select_state`) |
| `psjax/effects.py` | registry mapping JS callbacks to handler ids |
| `psjax/hooks.py` | abilities and items with stable ids |
| `psjax/callbacks.py` | the ported callbacks |
| `psjax/stats.py` | stat formulas and Showdown's fixed-point modifier math |
| `psjax/damage.py` | type effectiveness and the damage pipeline |
| `psjax/mechanics.py` | speed, grounding, boosts, status, HP |
| `psjax/moves.py` | one move: checks, accuracy, hits, secondaries |
| `psjax/engine.py` | turn order, switching, hazards, residuals, `step` |
| `psjax/teams.py` | teams from the pool or the procedural generator, and the action mask |
| `psjax/env.py` | `BattleEnv`, the observation, `rollout_batch` |
| `psjax/fog.py` | `FogOfWarEnv` and `FogState` |
| `psjax/coverage.py` | what is and is not modelled |
| `tests/test_damage.py` | damage against Showdown: scenarios and both sweeps |
| `tests/test_effects.py` | turn results against Showdown (`tests/scenario.py` builds each battle) |
| `tests/test_engine.py` | invariants over random battles, and targeted mechanics |
| `tests/test_batching.py` | batched execution == sequential, field by field |
| `tests/test_mechanics.py` | action masks, reverting on switch-out, Illusion under fog |
| `tests/test_fog.py` | fog hides what it should, and changes nothing underneath |
| `tools/dump_data.js` | Showdown → `data/gen9_raw.json` |
| `tools/dump_callbacks.js` | prints the JS source of chosen moves' callbacks, for porting |
| `tools/dump_teams.js`, `tools/build_team_pool.py` | Showdown's generator → `data/team_pool.npz` |
| `tools/showdown_damage.js` | damage from a real Showdown battle |
| `tools/move_sweep.py`, `tools/ability_sweep.py` | generate the sweeps' damage cases |
| `tools/showdown_effects.js` | turn results from a real Showdown battle |
| `tools/effect_cases.py` | the effect scenarios, as readable Python |
| `tools/showdown_lockstep.js`, `tools/lockstep.py` | whole battles in lockstep, and the report of what differs |
| `tools/psjax_bench.py`, `tools/showdown_bench.js` | the same benchmark on each engine |
| `tools/show_fog.py` | one battle's observation with and without fog, field by field |
| `data/*_truth.json` | the Showdown results the tests compare against |
