# psjax development notes

The long form of what the README summarises: the bugs the Showdown harnesses
caught, pass by pass, and how the engine's speed was measured and recovered.
This is a log, so figures are as measured at the time, and several predate later
changes: the CPU tables and the comparison with Showdown were taken before the
last ~90 moves and abilities were modelled, which roughly halved CPU throughput,
and the GPU figures before the lockstep fixes. The rules that still hold are
listed under "Performance" in the README and in `psjax/__init__.py`.

## Bugs the harnesses caught

The damage harness caught four: Thick Fat, Heatproof, Water Bubble and Purifying
Salt were on the wrong hook (Showdown reduces the *attacking stat*, not final
damage, and the rounding differs); Ice Scales was the reverse; Low Kick used
kilograms where Showdown uses hectograms; and Adaptability was missing entirely.

The effects harness caught eight more, several of them serious:

- **Every move healed its user 1 HP and dealt 1 recoil.** An absent fraction is
  compiled as `0/1`, and the guards tested the *denominator*, so they were always
  true; `fraction_of_max` then floors at 1. This quietly skewed every battle.
- **Enum index 0 collided with "absent".** `move_side_condition` and
  `move_volatile` defaulted to `0`, which *is* Stealth Rock and Confusion. Every
  move set Stealth Rock on its own side, and no move could ever confuse, because
  the guard `> 0` excluded the real index 0.
- **Status moves ignored type immunity**, so Thunder Wave paralysed Ground types.
  Showdown defaults `ignoreImmunity` to true for status moves but individual
  moves override it; the compiled mask already had this right.
- **Knock Off never removed the item** — the handler existed but no move was
  mapped to it, so only the base-power bonus applied.
- **Rapid Spin boosted Speed twice**, once declaratively and once in its handler.
- **Leech Seed could seed Grass types**: the declarative volatile was applied
  before the handler's immunity check.
- **Rough Skin and Iron Barbs used 1/6** instead of 1/8 (Rocky Helmet's fraction).
- **Defiant and Competitive only answered Intimidate**, not stat drops from moves.
- Weather-scaled recovery (Synthesis, Shore Up) used a plain fraction where
  Showdown quantises the factor to 4096ths, so it was a point off.

The ability sweep then caught three more, all of them abilities that were
half-wired — the switch-in half was there and the damage half was not:

- **Orichalcum Pulse** set the sun but did not boost Attack in it, and **Hadron
  Engine** set Electric Terrain but did not boost Sp. Atk on it. Both are
  5461/4096, not the 1.3 they are usually quoted as.
- **Slow Start** halved Speed but not Attack.

Modelling the last unmodelled moves and abilities turned up a further batch in
mechanics the engine already claimed. All of these are now pinned by Showdown
scenarios:

- **Sheer Force never applied in a battle.** `execute_move` never told the
  damage formula a move had secondaries, so the boost only existed in unit
  tests — which never exercised it either. It is 5325/4096, a point above
  `m(1.3)`, and it also deletes the secondaries it pays for.
- **Confusion expired before it could do anything.** It was applied with a
  one-turn counter, so the self-hit never happened. It now lasts Showdown's
  2–5 turns, at a 33% (not ⅓) self-hit.
- **Self-targeting volatiles landed on the opponent.** Magnet Rise, Charge,
  Focus Energy, Ingrain and the like applied their volatile to the target.
- **Status moves went straight through a Substitute**, and secondaries,
  contact abilities and Knock Off all fired on a hit the Substitute soaked.
- **Knock Off removed items even when it missed** or hit a Protect; handler
  effects now wait for the move to connect.
- **Defiant and Competitive ignored secondary drops** such as Icy Wind's.
- **Own Tempo blocked flinching** (it blocks confusion); Inner Focus is the one
  that stops flinching.
- **Flare Boost, Toxic Boost and the pinch abilities were on the wrong hook**:
  the first two modify base power and the pinch abilities the attacking stat,
  not the other way round. The sweep never burned, poisoned or pinched an
  attacker using a move of the right type, so two contexts were added that do.
- **Water Absorb and friends absorbed moves that were never used** — a
  sleeping attacker's Surf still healed the target.
- **A sleeping or flinching Pokemon still ticked its confusion** and could hit
  itself; Showdown stops at the first BeforeMove handler that says no.
- **Self-drops came with a missed move** (a missed Draco Meteor still lowered
  Sp. Atk).
- **A Fire move in heavy rain dealt 1 damage** instead of failing, and the same
  for Water in harsh sun.
- **Thousand Arrows could not hit Flying types**: its immunity-bypass mask was
  read by the defender's type rather than the move's.
- **Protect was blocked by Psychic Terrain** whenever the opponent was grounded,
  and Clangorous Soul by the opponent's Soundproof: both checks now only apply
  to moves aimed at the foe.

## Whole battles in lockstep

The scenario harnesses check one turn at a time. `tools/showdown_lockstep.js`
plays complete Random Battles -- Showdown's own teams, random legal choices --
and records every decision; `tools/lockstep.py` replays the same games in
psjax and compares the two states after every decision: HP, status and its
counters, items, abilities, formes, Tera, PP, boosts, volatiles, hazards and
screens with their turns, weather and terrain with theirs, Trick Room, who has
to switch, and the winner.

The two engines draw random numbers in different orders, so their streams can
never be lined up. Instead every random word is pinned to one constant `w` in
both. Showdown's `random(n)` is `floor(w * n / 2**32)`, so a constant word turns
every roll into a fixed threshold -- `w = 0` hits, crits and procs everything,
`w` near `2**32` nothing -- and both engines become deterministic. Each game is
played under nine values of `w`. Where only values differ, psjax is resynced to
Showdown and the game goes on, so one bug does not hide the next; a game stops
only when the two have diverged structurally (a Pokemon fainted in one and not
the other).

Before the fixes below, 82% of decisions in 900 games matched Showdown exactly
and only 6 games matched throughout. A first pass took that to 99.7%; a second,
to 99.93-99.97%; a third, to 99.99% (seed 1), 99.996% (seed 7), 99.993% (seed
13) and 99.999% on 2,700 games recorded for it (seed 21, about 142,000
decisions) -- 12 differing decisions in 282,659, every one of them a known
case below, and every game of all four replayed to the end. What it caught,
beyond what the scenario harnesses could see:

- **Items that did nothing.** Life Orb never took its recoil (only the boost
  existed). White Herb, Flame Orb, Toxic Orb, Weakness Policy, Light Clay,
  Throat Spray and Booster Energy had no behaviour at all (Booster Energy was
  never used up, so it re-armed on every switch-in); Air Balloon never popped
  and Focus Sash was never consumed. Soul Dew missed its Dragon boost, and the
  forme items (Adamant Crystal, Griseous Core, Ogerpon's masks) their 1.2x.
- **Turn structure.** Terastallization happened when the Pokemon moved rather
  than at the start of the turn, so a slower Pokemon was hit with its old
  typing. A self-switch by the second mover ran the residuals before its
  replacement arrived. Showdown makes chosen switches one at a time but
  replacements all at once, and the entry effects follow different orders.
  Residuals kept running after a side had lost, and a double knockout was
  called a tie where Showdown gives it to whoever fainted last.
- **Moves.** Outrage, Petal Dance and Thrash never locked in (no fatigue
  confusion). Trick Room, Throat Chop, Heal Block (Psychic Noise), Struggle and
  binding moves did nothing. Roost healed twice, and failed Roosts still shed
  Flying. Non-Ghost Curse cursed the foe, Heal Bell cured only the user, No
  Retreat and Fillet Away boosted twice, Diamond Storm ignored its 50%, and
  Tri Attack and Dire Claw never inflicted their status. Protect and Endure
  succeeded with nothing left to act, Defog cleared the user's own screens,
  and Revival Blessing switched its user out.
- **Abilities.** Slow Start never activated. Mega Launcher keyed on the
  `bullet` flag, Assault Vest and friends on the move's category rather than
  the stat it hits (Psyshock), and Transistor was still 1.5x. Supreme Overlord
  gave +20% per fallen ally instead of ~10%; Protosynthesis and Quark Drive
  never woke to sun or terrain set mid-battle. Flash Fire's boost, Sand Force,
  Hustle's accuracy, Sleep Clause Mod and the Tera 60-power floor were missing.
- **Numbers.** Recoil, drain and healing moves round in Showdown; toxic floors
  the sixteenth before multiplying; most "1.3x" effects are 5325/4096, a point
  above `m(1.3)`; Pressure only charges moves that target its holder; the 2-5
  hit table is 35/35/15/15, and Loaded Dice re-rolls rather than flooring at 4.

The second pass:

- **Ground immunity.** Nothing made an Air Balloon or Magnet Rise holder
  immune to Ground moves -- only the type chart and Levitate did -- and a
  Flying type grounded by Gravity or Smack Down was still immune. Ground moves
  now go by `isGrounded`, as Showdown's `runImmunity` does.
- **The residuals** ran all of one side's, then all of the other's. Showdown
  runs them effect by effect, fastest first, and stops at the knockout that
  decides the battle -- which decides who wins when both sides are on their
  last legs. They now run in phases by Showdown's residual order, and so do
  Shed Skin (before poison) and Leftovers (before Bad Dreams).
- **What a player may choose.** Recharging offered moves, switches and Tera;
  Mean Look, Block, Spirit Shackle, Anchor Shot and Thousand Waves never
  trapped; a Choice lock outlived the item that set it (Trick, Switcheroo);
  a side's Tera came back after its Terastallized Pokemon fainted and was
  revived, and was offered to Ditto transformed into Ogerpon.
- **Damage.** Adaptability doubled a Terastallized user's old types; Body
  Press missed Choice Band and Tablets of Ruin (Showdown keys attack modifiers
  on the category, not the stat); Sacred Sword kept the target's Defense drops;
  Ivy Cudgel lost its mask's type once Terastallized; burn halved Facade; the
  Forces of Nature's storms took Hurricane's sun penalty; Unaware's accuracy
  rule was backwards; Double Shock stripped a Terastallized user's Electric
  type, which `setType` refuses, and never failed without it.
- **Moves.** Disable lasted a turn too long; a Hyper Beam that missed still
  needed recharging, and recharging did not count as Truant's idle turn;
  Struggle used the priority of whatever sat in slot 0; Rage Fist forgot hits
  on switching and counted moves, not hits; a phazed slower Pokemon still
  used its move; Dragon Tail dragged through a Substitute; Stomping Tantrum
  doubled after Protect but not after a status move that failed; Poltergeist,
  Aurora Veil without snow, Strength Sap at -6 and a second Tailwind did not
  fail; Burning Jealousy and Alluring Voice ignored their condition; Lunar
  Dance did not restore PP.
- **Abilities and items.** Defiant and Competitive answered once per move,
  not once per stat lowered; Mold Breaker did not get past Clear Body;
  Booster Energy could be Knocked Off a Paradox Pokemon; a Terastallized
  Ogerpon's Embody Aspect did not boost again on re-entry; Heatproof did not
  halve burns; healing berries were eaten (to no effect) under Heal Block; a
  Lum Berry did not cure Outrage's fatigue; a lead's White Herb ignored
  Intimidate; Gooey and Tangling Hair answered once per multi-hit move.

The harness itself gained the cases above, items recorded as the sets have
them (a lead's White Herb may be spent before the first turn), and a stop to
comparing anything but the outcome once a battle is won: Showdown stops at the
deciding knockout, where psjax finishes the move and the residuals.

The third pass, on the 2,700 seed-21 games:

- **Destiny Bond did nothing**: the volatile went on, but knocking out its
  user never took the attacker down. It now does (the attacker faints second,
  which wins a double knockout for its side), ends when its user next tries
  to move, and fails used twice in a row.
- **Multi-hit moves** now play out hit by hit where it shows: Weak Armor,
  Stamina and Water Compaction move the Defense the later hits meet;
  Multiscale and Shadow Shield halve only the first hit; Static, Flame Body,
  Effect Spore and Cursed Body roll on every hit (they rolled once per move),
  and a Flame Body burn halves the hits after it; a Sitrus, Oran or Figy
  Berry is eaten between hits and the rest land on the healed HP; Toxic
  Debris lays a layer per hit; the hits after Ice Face breaks meet Noice
  Eiscue's Defense; Seed Sower's terrain powers the hits after the first.
- **Beat Up** took each hit's power from the party member's current forme
  (Terapagos-Terastal) where Showdown reads the species its set names, and
  went through the party in team order rather than Showdown's (which
  switching reshuffles).
- **Berries and Updates.** Showdown eats a berry at an Update: after each
  action, and in the residuals only after the weather's turn. So a berry
  the Sandstorm chip triggers goes down before Harvest, which can grow it
  back that same turn, while one that poison triggers waits until after
  Harvest. And when a Pokemon with Unnerve leaves, the foe eats the berry it
  held back at once -- before the newcomer's own Unnerve has started.
- **Sandstorm and Snow** raise Sp. Def and Defense with Showdown's `modify`
  on the stat itself, ahead of the chained modifiers; folded into the chain,
  as they were, an Assault Vest in the sand came out a point off.
- **Moves.** Counter and Mirror Coat with nothing to return did a point of
  damage instead of failing; Parting Shot switched out against Clear Body;
  Psychic Fangs and Brick Break hit through the screens they were breaking;
  Avalanche doubled against a replacement that had not hit; Shell Side Arm
  took a tie as Physical rather than a coin flip; Strength Sap healed off
  Liquid Ooze; a status move that changed nothing (Sunny Day in the sun) did
  not count as failed for Stomping Tantrum; Rapid Spin and Ice Spinner did not
  clear hazards or terrain through a Substitute; Beak Blast burned contact
  after it had gone off; Taunt lasted a turn too long on a Pokemon that had
  just switched in; Endeavor at no less HP than its target did nothing
  rather than failing, so it still made contact (Gooey); a secondary's stat
  drop landed on a target the hit had knocked out (and Mirror Armor bounced
  it); a Choice-locked Ditto stayed locked after Transform, where Showdown
  drops a lock on a move the Pokemon no longer has.
- **Abilities and items.** Trace now waits for a target to copy (the copied
  ability's entry effect does not run); Thermal Exchange, Custap Berry and
  Water Bubble's burn immunity were missing; Reckless did not power High Jump
  Kick; Libero changed type for a move with nobody to aim at; Magic Bounce
  bounced from a fainted holder, and a bounced Roar dragged out the wrong side;
  Gulp Missile transformed a Ditto; an Air Lock that had fainted still kept
  the weather off; Tera Shift came after the hazards; the Stellar Tera
  60-power floor was missing. Healing berries held back by Heal Block are now
  eaten the turn it ends, and drain heals before Gulp Missile or Rough Skin
  answer the hit.

Still different, and known: Dancer only copies status dances (a damaging
dance would need a third pass of the move engine every turn); the per-hit
Defense, burn, berry and terrain effects assume each earlier hit reached the
Pokemon (exact without a Substitute). Two volatiles end at the residuals in
Showdown and earlier here, which shows only at a decision mid-turn: a binding
move's hold once the binder has left (inert by then in both), and a two-turn
move's charge after its second turn. Under the pinned word, Showdown settles a
Speed tie between two switches the other way from moves, which the harness
does not model.

`tools/lockstep.py` prints these as a table of differing fields, with the
battles and decisions each one touched, and writes every differing decision
with Showdown's log for that turn to a report.

## Performance history

### Batching on CPU

Battles run in parallel through `jax.vmap`, and batched results are bit-identical
to stepping each battle on its own (`tests/test_batching.py` asserts this field
by field).

```python
env = BattleEnv()
states = env.reset_batch(jax.random.split(key, 1024))     # 1024 battles
states, obs, rewards, done = env.step_batch(states, actions)

final, rewards = rollout_batch(env, states, keys)         # play them all out
```

Measured on one CPU device (8-core Apple M1) by `tools/psjax_bench.py`, which
plays complete battles to their end under uniformly random legal actions:

| batch | compile | battles/s | turns/s | env steps/s |
| --- | --- | --- | --- | --- |
| 1 | 17.3 s | 5.1 | 905 | 1,063 |
| 64 | 18.5 s | 47.8 | 3,578 | 48,180 |
| 256 | 16.5 s | 78.9 | 5,598 | 79,519 |
| 1024 | 16.0 s | 110.7 | 7,329 | 111,596 |
| 4096 | 16.0 s | 140.4 | 9,159 | 141,536 |
| 8192 | 16.7 s | 191.3 | 12,174 | 192,797 |

Compile time is a flat one-off and barely moves with batch size. It is also the
only part of this that is slow enough to notice, which makes one mistake
expensive: `rollout_batch` must stay under `jax.jit`. As a bare `vmap` of the
scan it was an eager XLA call that recompiled the whole rollout on *every*
invocation -- about 20 s a call, against 0.03 s once the compile is cached.

### Against Showdown itself

`tools/showdown_bench.js` is the same benchmark against Showdown's own engine:
complete `gen9randombattle` games, uniformly random legal choices, the same
reported fields. It drives `Battle` directly rather than through `BattleStream`,
so Showdown is measured on engine work rather than protocol plumbing. Same
machine, Showdown v0.11.11 on Node:

| | Showdown | @256 | @1024 | @4096 | @8192 |
| --- | --- | --- | --- | --- | --- |
| battles/s | 37.1 | 78.9 | 110.7 | 140.4 | 191.3 |
| turns/s | 2,176 | 5,598 | 7,329 | 9,159 | 12,174 |
| mean turns | 58.6 | 71.0 | 66.2 | 65.2 | 63.6 |
| compile | none | 16.5 s | 16.0 s | 16.0 s | 16.7 s |

The `@n` columns are psjax batch sizes.

About **5.2x on battles and 5.6x on turns** at a batch of 8192 (repeat runs vary
by a few percent), and the gap is still widening there while Showdown's rate
stays flat. Sharding that batch across threads rather than handing it to one
`vmap` takes it to **9.6x and 10.4x** -- see "Filling the machine". Compilation
is a fixed cost Showdown never pays, so the crossover is around **800
battles**: below that, shelling out to Showdown finishes sooner.

Four things the ratio does not say:

- **Showdown is doing more work per battle.** It emits a full protocol log,
  implements every held item's behaviour (several were still missing here at
  the time), and supports every format and generation. Part of its cost buys
  what this package does not have. These figures also predate modelling the last
  ~90 moves and abilities, which on an 8-core Windows machine halved CPU
  throughput (≈102k to ≈51k env steps/s at a batch of 1024, both measured back
  to back) and doubled compilation (13 s to 26 s); see "Since modelling the
  remaining moves and abilities" below for the GPU.
- **A batch finishes at the pace of its slowest battle**, so `battles/s` --
  whole batch over wall time -- is dragged down by the tail. `env steps/s`
  (192,797 at 8192) is the rate without that effect.
- **The turn counts are not the same**, 63.6 against 58.6, because psjax has no
  Endless Battle Clause and its stalemates never resolve; 43 of 8192 battles had
  not ended after 1000 steps. `turns/s` is the metric this does not distort.
- **Showdown's random chooser fell back** to `default` on 37 of roughly 11,700
  decisions (0.3%), where a uniformly picked option turned out to be illegal.

### What keeps it fast

The compiled program is one enormous basic block, and XLA's cost is superlinear
in *basic-block size*, not in operation count. For a long time this package had
to force `--xla_backend_optimization_level=0` because `vmap(step)` would not
finish compiling at all: a batch of two ran past 150 seconds where a batch of one
took six. Two fixes removed that, and the engine is about five times faster for
it. Both are easy to undo by accident:

**Copies of the big pieces.** `run_action` (the whole move engine) and
`switch_to` (hazards, entry abilities) are large. Running them from a
`lax.fori_loop` over the two players puts *one* copy in the compiled graph; a
Python loop puts one per player. Collapsing the two action slots took the program
from 99,901 HLO operations to 58,469, and compile from 28 s to 12 s. Getting this
wrong the other way, with `switch_to`, once cost 4x throughput. The loops in
`run_turn` (one for switch-ins, one for the two action slots) and in
`resolve_phazing` are deliberate.

**Rank.** Mapping the damage calculation over a move's hits only needs the damage
roll to vary, and `vmap` batches just the values that depend on it. But
Technician tests `base_power <= 60`, and with a per-hit scaled power that test
pulled the entire forty-step modifier chain up a rank along with it. That single
comparison was the difference between compiling at optimisation level 1 and not
compiling at all — same operation count either way. `calc_damage` now takes the
unscaled power for that test (`technician_power`), which is exactly equivalent:
the only moves that scale power per hit are Triple Kick and Triple Axel, and all
of their per-hit powers are under the threshold regardless.

Diagnosing this was mostly a matter of measuring HLO size with
`jax.jit(f).lower(...).as_text()`, which is cheap, rather than compile time,
which is not.

**Recomputation.** XLA fuses cheap elementwise producers into their consumers,
and a value at the end of a long chain of them -- a damage number, whether a move
connected -- is recomputed inside *every* kernel that reads it. The move engine is
exactly that shape, and modelling the last ~90 moves and abilities multiplied the
readers: the batched CPU step became four times slower while the program grew
only 60%, and a single Future Sight damage calculation made the residuals twenty
times slower than the rest of them put together. `state.barrier` (an
`optimization_barrier`) on the handful of values at the end of those chains --
whether a move connected, its damage, Future Sight's damage -- makes each reader
use the stored value instead, and cut the batched CPU step about threefold (49 ms
to 17 ms at 1,024 battles) -- though that is still about twice the 8 ms of the
engine before those mechanics, measured back to back on an idle machine. A
component that is cheap timed in isolation but slow in context is the signature
of this. (Measure the two versions back to back: on a machine that is also running
something else, the old engine's timings moved by half while the new one's barely
did, which once made the gap look like 10%.)

Barrier the values, not the state. A barrier on the whole `BattleState` stops
recomputation just as well and made the CPU step faster still, but it forces the
entire state out to memory at each boundary: on the GPU, where a large batch is
bound by memory traffic, that made the step 25% slower. Likewise, `slot_get` stays
a masked sum rather than a chain of selects -- the selects saved a few GPU kernels
but let the chains fuse back into their readers on the CPU, doubling its step.

**Serial chains and repeated rewrites.** The lockstep fixes (see "Whole battles in
lockstep" above) first made the batched CPU step 55% slower, 17.4 ms to 27.0 ms at 1,024
battles, while the lowered program grew only 18%. Op counts could not say why.
What found it was charging measured time to source lines: a profiler trace gives
each kernel's time, and the compiled module's stack frames say which lines its
ops came from. Three patterns, each cheap on its own line and expensive in
context:

- A `scan` whose carry grew from four values to seven (Rough Skin per hit,
  hits that reached the Pokemon). Unrolled, it is a serial chain that nothing
  around it can fuse with, and it cost a quarter of the move engine. Every
  carry was a running total or "the first hit that ...", so the multi-hit
  accounting is now prefix sums over all ten hits.
- A helper that derives a value from the state at every call site, mid-chain:
  `is_grounded`, for Misty Terrain, inside `confuse` and `status_immune`.
  The move engine passes in the value it already has.
- Several writes to one field, each read back by the next: a drop, Defiant's
  answer, Mirror Armor's bounce and the answer to that. `apply_boosts` now works
  out both boost rows and writes them once.

With those, and switch-ins taking two arrivals per step rather than three, the
step was back to 17.5 ms. The second pass of fixes then made `apply_boosts`
twelve times slower in one line: four updates of the turn's raised / lowered
flags, each reading a change vector at the end of the boost chain -- the
recomputation pattern above. Barriering the four vectors and folding the flags
into one write took the step to 14.6 ms, faster than before any of this, with
compile at 15.5 s (from 13.9 s) on that machine.

The third pass made multi-hit moves play out hit by hit, and the first try --
rebuilding the defender's state inside the per-hit `vmap` so Weak Armor's
Defense drop reached the next hit -- added 5 s of compile, because every value
that read the defender became per-hit. `calc_damage` now takes the few things
that vary per hit as small deltas (`def_stage_delta`, `full_hp`, `burned`)
and the rest stays shared. The move's `src` / `recv` sides, read by every
effect handler, are barriered for the same reason as above. Ice Face's
Defense goes in the same way (`def_raw`), and Seed Sower's terrain as a
second copy of just the terrain links of the base-power chain, picked per hit.
The step ended about 13% under the last commit's, run alternately on the same
machine (15.9-16.2 ms against 17.8-19.4 ms), with compile level with it.

### Compiling for GPU

XLA:GPU spends its time in different places from XLA:CPU: mostly the
priority-fusion pass, whose cost grows with how many consumers the busiest
values have, then LLVM on each fused kernel. Fusion decisions depend on the
batch size, so compile time used to jump around with it. XLA compile of
`jit(vmap(env._step))` on an RTX 4070 (JAX 0.11.2, CUDA 13, WSL2), the faster
of two runs on an otherwise idle machine; tracing and lowering on top of it
went from 4.1 s to 2.5 s:

| batch | before | after |
| --- | --- | --- |
| 64 | 15.7 s | 8.0 s |
| 256 | 15.3 s | 7.8 s |
| 1024 | over 15 min | 7.8 s |
| 4096 | 15.4 s | 8.0 s |
| 8192 | 15.5 s | 8.3 s |

At 1024 fusion built two kernels of 2,409 operations, mostly Threefry rounds and
division corrections, and one compiler thread spent over thirteen minutes on a
single kernel before the run was stopped. The changes below, with the ones in
the next section, took the program from 23,309 HLO operations to 11,752 (from
15,017 to 5,907 in the move loop):

- **Randomness is drawn in bulk.** Each `jax.random` call inlines a Threefry
  hash of about a hundred operations, and a key per decision put ~56 of them in
  the move loop -- 40% of it. `run_turn` now draws every random word a turn can
  need from a handful of hashes, outside the loops, and consumers take a
  `uint32` word (`mechanics.random_words`, `moves.MOVE_WORDS`).
- **No `lax.switch` over effect handlers.** With a batched index, a switch runs
  every branch at the batch shape and selects each of its 15 outputs across all
  43 branches. `run_effect` runs the handlers directly and each field selects
  only among the handlers that write it. That removed a quarter of the traced
  program.
- **No `//` on signed integers.** Python semantics make every floor division a
  truncating divide plus a sign correction. Showdown's modifier chain divides by
  4096, which is exactly an arithmetic shift; the other divisions are of values
  that cannot be negative (`stats.floordiv`).

Order mattered for scatters, which were most of the kernels (225 of 400).
Rewriting them as selects made compile half again *slower* at first, because the
scatters were fusion barriers keeping kernels small; after the changes above it
costs nothing, and it is the largest part of the runtime gains in the next
section. No XLA flag helped. `--xla_backend_optimization_level=0`,
`--xla_llvm_disable_expensive_passes` and `--xla_gpu_autotune_level=0` were all
within noise of the default, and `--xla_gpu_disable_gpuasm_optimizations` and
disabling command buffers made the step two and three times slower.

What does help is not compiling at all. JAX's persistent cache stores the
executable on disk, and a later process loads it in about a second instead of
recompiling; tracing and lowering are still paid. Set the directory before
starting Python:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
```

### Running on GPU

On the same RTX 4070, one step of the benchmark (action sampling plus
`env.step`) and the rate of complete games when finished battles are replaced
every 16 steps and stalemates are cut at 500 turns -- the rate an RL actor loop
sees. Measured on an otherwise idle GPU; before is the engine prior to the
changes below:

| battles in flight | step, before -> after | complete games/s, before -> after | peak memory, after |
| --- | --- | --- | --- |
| 1,024 | 1.95 -> 1.12 ms | | 129 MB |
| 4,096 | 1.91 -> 1.10 ms | | 244 MB |
| 16,384 | 2.22 -> 1.21 ms | 87,400 -> 165,000 | 334 MB |
| 65,536 | 6.89 -> 3.11 ms | 128,900 -> **304,500** | 250 MB |
| 262,144 | 31.6 -> 15.7 ms | 109,300 -> 221,100 | 521 MB |
| 1,048,576 | fails -> 73.3 ms | fails -> 187,900 | 2.1 GB |
| 1,572,864 | not run -> 111 ms | | 3.1 GB |

Up to about 16k battles a step is bound by kernel launches, not arithmetic, so it
costs the same whatever the batch; past about 32k the GPU is busy and the step
grows with the batch. Complete games per second peak at around 65k in flight
(17.4 million turns a second) and fall off beyond it. The two versions play
exactly the same games: the steady-state runs completed 221,324, 885,832 and
3,543,583 games before and after alike.

Four things halved the step, and each is easy to undo by accident:

- **No scatters.** `x.at[i].set(v)` with a traced index is a scatter, and on GPU
  each one is a kernel of its own with a copy of its operand in front of it.
  They were half the GPU time and most of the 1,308 kernel launches per step.
  State is written with `state.set_at`, an elementwise select, and a step now
  launches about a quarter as many kernels.
- **No batched `lax.cond` or `lax.switch`.** With a batched predicate a cond
  runs both branches and selects, which is fine, but it first broadcasts every
  operand of its branches to the batch -- including the data tables they read.
  At 262k battles the type chart alone went out as a 378 MB array on every step.
  `state.select_state` writes the select out, and peak memory halved with it.
- **Switches resolve once.** A switch outranks every move, so the switch-ins
  (and, on a resume, the owed replacements) run in one loop ahead of the move
  slots, instead of `switch_to` being evaluated inside each slot as well.
- **The multi-hit loop is unrolled.** It was ten GPU iterations per move, each
  launching kernels to update three integers.

The limit on batch size here is WSL2 rather than the GPU: a single CUDA
allocation there fails from about 4.3 GiB up, which caps XLA's default memory
pool, so 1.5M battles (3.1 GB) run and 2M do not.
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` allocates buffer by buffer instead and
runs 2M battles at 211 ms a step, but it makes every step about 70% slower (1M
battles: 123 ms against 73).

#### Since modelling the remaining moves and abilities

The tables above are the engine before its last ~90 moves and abilities. Same
RTX 4070 under WSL2, same benchmark (step = action sampling plus `env.step`,
best of five ten-step windows; games per second with finished battles replaced
every 16 steps and stalemates cut at 500 turns), both versions measured in the
same session:

| battles in flight | step, before -> now | complete games/s, before -> now | compile |
| --- | --- | --- | --- |
| 1,024 | 2.02 -> 3.09 ms | | 8.9 -> 18.2 s |
| 4,096 | 1.82 -> 3.15 ms | | 9.1 -> 18.6 s |
| 16,384 | 1.33 -> 2.75 ms | 159,900 -> 66,900 | 9.4 -> 18.6 s |
| 65,536 | 3.28 -> 9.25 ms | 291,200 -> 95,700 | 8.9 -> 17.8 s |
| 262,144 | 16.1 -> 49.1 ms | 216,000 -> 69,700 | 10.2 -> 20.1 s |

Both backends pay for the new mechanics: about 2.2x per step on the CPU, and on
the GPU 1.5x at small batches rising to 3x at large ones. Batched battles on the
GPU are bound by memory traffic, and
XLA's cost analysis puts the step at roughly 41 KB moved per battle against 16 KB
before. Most of the increase comes from the rarely-used mechanics, which every
battle computes regardless: forme changes, Transform and switching back out each
rewrite team-wide arrays (stats, moves, PP, types) several times a step, and the
per-team and volatile fields grew. It is not one hotspot -- stubbing out any
single piece saves a few percent -- so getting the old speed back is a layout
change rather than a tweak: keeping the active Pokemon's mutable battle data in
per-side arrays, written back to the team only on switching out, would let those
rewrites touch a few bytes instead of the team. Results are unaffected: a batch of
512 battles plays out bit-identically on the GPU and the CPU, every field after
every step.

### Filling the machine

One `vmap` over a large batch does not saturate the CPU: at 8192 it keeps only
about 3.7 of 8 cores busy (`cores_used` in the benchmark output). XLA:CPU
parallelises inside a kernel only so far, and the rest of the machine idles.
Splitting the same work across Python threads fixes it, because JAX releases the
GIL while XLA runs -- the threads genuinely overlap:

| 8192 battles | battles/s | turns/s | cores | compile | total wall |
| --- | --- | --- | --- | --- | --- |
| one `vmap` of 8192 | 191.3 | 12,174 | 3.68 | 16.7 s | 61.6 s |
| 2 threads x 4096 | 246.4 | 15,451 | 5.30 | 16.7 s | 52.0 s |
| 4 threads x 2048 | 298.3 | 18,813 | 6.67 | 16.8 s | 46.3 s |
| 8 threads x 1024 | **355.9** | **22,699** | 7.49 | 16.8 s | **42.0 s** |
| 8 processes x 1024 | 281.3 | 18,623 | ~7.8 | 56-62 s | 98.8 s |

Threads are the win: 1.9x the single-batch throughput, and
`tools/psjax_bench.py --shards 8 8192` is the whole change.

Throughput tracks the core count almost exactly -- 52.0, 46.5, 44.7 and 47.5
battles per second per busy core at one, two, four and eight shards, which is
flat within run-to-run noise. The threads are not buying concurrency so much as
collecting cores the single `vmap` never asked for, and the shrinking gain per
doubling (1.29x, 1.21x, 1.19x) is the core count running out rather than
coordination overhead setting in. Four to eight still pays despite the second
four being the M1's efficiency cores.

Processes pin the cores marginally harder and are still a quarter slower, which
is the interesting part. Each one carries its own copy of the data tables and its
own XLA runtime, and the shared executable and shared tables of the threaded run
are worth more than that last 0.3 of a core. They also pay the compile eight
times: eight concurrent LLVM runs contend badly, 56-62 s each against 16.8 s
alone, which is most of why the end-to-end wall is more than twice the threaded
one.

Also tried and rejected: `--xla_force_host_platform_device_count=<cores>` with a
`pmap` over the devices. Forcing N host devices splits the CPU thread pool N ways,
and measured end to end it came out ~10x slower than a plain `vmap` on one
device. Threads get the parallelism that approach was reaching for without
partitioning the pool.
