# Cadence

Cadence is a Minecraft agent harness with frozen model weights. Within a game, a program gate decides whether a skill enters the library. Between games, a coach rewrites a versioned playbook. A candidate playbook is promoted only when it strictly beats an unchanged copy of the incumbent on the same promotion world. The exam gates, budget, seeds and promotion rule are fixed outside the agent, and the coach cannot edit them.

This repository publishes the Cadence layer. The execution stack is a locally patched Voyager fork and is not distributed here.

## Layout

| Path | Contents |
|---|---|
| `cadence/` | Inner-loop runtime, playbook, exam scoring, coach and outer-loop promotion |
| `playbooks/p1.yaml` | Starting playbook |
| `exam/tech_tree_v2.yaml` | Six-gate exam, from wooden pickaxe to diamond pickaxe |
| `minecraft/` | Fabric 1.19 manifest and recipe table |
| `configs/voyager.local.yaml.example` | Model config example, with no secrets |
| `scripts/` | Single-game, outer-loop, server and Better Respawn build entry points |

## Required Voyager fork

Cadence imports the `voyager` package and requires the fork to provide the behaviours below. Unpatched upstream Voyager is not a drop-in replacement.

- Upstream: [MineDojo/Voyager](https://github.com/MineDojo/Voyager), commit `55e45a880755d0c8c66ca7fb5fe7962ac8974f89`
- `voyager/env/bridge.py`: `reset(options=...)` passes `strict` through to the bridge. Cadence always starts with `strict=True`
- `voyager/env/mineflayer/index.js`: when `strict` is true, the bot receives no free crafting table, furnace, chest or iron pickaxe; a stuck bot emits an observation event instead of being teleported
- The same file aborts a pathfinding step that moves less than 1.5 blocks in 15 seconds
- `/pause` still returns while the server is paused; `pause()` and `unpause()` use a 60-second timeout
- Local adaptations for current LangChain, Chroma and Node dependencies

Place the fork at `third_party/Voyager`. The entry scripts add that directory to the Python path.

## Environment

- JDK 17, with `JAVA17_HOME` pointing at that JDK
- Python 3.10 or newer
- Node.js, for Voyager's mineflayer bridge

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r third_party/Voyager/requirements.txt
pip install pyyaml
cd third_party\Voyager\voyager\env\mineflayer
npm install
cd mineflayer-collectblock
npx tsc
```

The TypeScript build of `mineflayer-collectblock` may report type errors and still emit `lib/`.

Copy the config and supply keys:

```powershell
copy configs\voyager.local.yaml.example configs\voyager.local.yaml
```

Keys are read from the environment-variable names in the config, or from `configs/.env`. The decision model uses `/systemone` under `jev.base_url`.

Build the Better Respawn jar required by the server:

```powershell
python scripts\build_better_respawn.py
```

## Run

Activate the virtual environment and set `JAVA17_HOME` first.

```powershell
python scripts\cadence_play.py
python scripts\cadence_play.py --macro-steps 5
python scripts\cadence_loop.py --rounds 1 --candidates 2
```

Single-game results are written to `runs/cadence_play/` or `runs/cadence_test/`. Outer-loop state is written to `runs/outer/`.

One outer-loop round plays the incumbent on the Play seed, lets the coach write candidates from the trace, and compares those candidates with an identical incumbent copy on the same Test seed. Only the best candidate that finishes without error and scores strictly higher is promoted. The score is the number of gates passed, then the time of the last recorded gate. A tie keeps the incumbent.

### Reading a promotion decision

After the one-round example, open `runs/outer/r1_decision.json`. Compare each entry in `candidates` with `control_score` and check `reason` if `promoted` is `null`. The `incumbent` in that file is the playbook that **started** the round. To see which playbook carries forward, read `incumbent` in `runs/outer/state.json`.

The Test seed helps choose the playbook. To check whether the choice generalizes, compare the selected playbook and its predecessor on separate worlds, as in [Cadence, Section 2.3](https://arxiv.org/pdf/2612.46053#page=6). [Wang et al., Section 8.3](https://wkqdzkd.github.io/Awesome-Reliable-Self-Evolving-Agents/Diving_into_Reliable_Self-Evolving_Agents_A_Survey.pdf#page=55) discuss why that comparison needs fresh evidence.

## Not included

The manuscript, experiment ledger, spectator client, Voyager comparison arm and experiment matrices are outside this repository.

## License

Cadence is released under the MIT License. See `LICENSE`.

`minecraft/recipes-1.19.json` is a name-based export of crafting recipes from minecraft-data, which is also MIT. See `NOTICE`. Minecraft, Fabric and the patched Voyager fork are not part of this repository and keep their own terms.
