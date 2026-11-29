# Experiment catalog

The training presets record model and optimizer settings. The evaluation suite records the training seeds and shared panels. [Installation and run guide](../README.md) · [Evaluation suite config](../experiments/dqn-evaluation.json)

## Completed training experiments

All arms used Double DQN and seeds 42–44. Each run initially trained for 51,200 episodes. Seed 42 continued to 148,480 episodes (4,171,829 learner decisions) in the temperature arm and to 179,200 episodes (4,107,663 learner decisions) in the spatial-global arm.

| Name | Config | Description |
| --- | --- | --- |
| 20% Heuristic opponents | [Training preset](../experiments/double-dqn-mixed-full.json) | Uses Heuristic opponents in 20% of training episodes and a periodically refreshed copy of the learner in the rest. |
| 50% Heuristic opponents | [Training preset](../experiments/double-dqn-half-heuristic-full.json) | Raises the Heuristic share to 50%. |
| Immediate-win supervision | [Training preset](../experiments/double-dqn-immediate-win-full.json) | Adds an auxiliary loss with weight 0.1 and a 0.1 Q-value margin to rank an immediate win above legal alternatives. Keeps the Heuristic share at 20%. |
| Temperature-controlled exploration | [Training preset](../experiments/double-dqn-temperature-full.json) | Keeps immediate-win supervision and samples legal actions from a softmax over their Q-values. The temperature anneals from 0.5 to 0.025 over 750,000 learner decisions. |
| Public move history | [Training preset](../experiments/double-dqn-history-full.json) | Adds the opponent’s last four public card plays and their board targets to the supervised model’s inputs. |
| Spatial model | [Training preset](../experiments/double-dqn-spatial-full.json) | Keeps immediate-win supervision and the 20% Heuristic share. Uses eight board planes and a convolutional head that scores ordinary plays, wild Jacks, and removal Jacks for each square. A separate head scores dead-card exchanges. |
| Spatial-global model | [Training preset](../experiments/double-dqn-spatial-global-full.json) | Projects the exchange head’s 128 whole-board features to 32 channels and adds them to each square’s features before ReLU and the play head. Adds 4,128 trainable parameters. |

## Results

The table covers the six original arms and averages seeds 42–44 at the saved evaluation checkpoints nearest 1,319,372 learner decisions for each run. The checkpoints span 1.31–1.36 million decisions. Win rates use 128 shared validation deals, each played from both seats. The tactics columns report how often a move that wins immediately or claims the first sequence ranked first on fixed sets of 334 and 480 positions, respectively.

| Name | Win rates (Heuristic · Random) | Tactics immediate win | Tactics first sequence |
| --- | ---: | ---: | ---: |
| 20% Heuristic opponents | 16.4% · 90.9% | 25.1% | 17.9% |
| 50% Heuristic opponents | 14.3% · 90.6% | 27.2% | 18.3% |
| Immediate-win supervision | 26.2% · 94.3% | 44.9% | 38.4% |
| Temperature-controlled exploration | 20.1% · 92.8% | 42.4% | 34.0% |
| Public move history | 23.6% · 93.2% | 48.6% | 37.3% |
| Spatial model | 28.3% · 96.7% | 83.8% | 84.8% |

The combined figures reuse the saved evaluations for all six arms. Each arm keeps its original checkpoint sampling grid. Dots show individual seeds at their checkpoint decision counts, and lines connect the three-seed means at the mean decision count.

![Validation win rates against Random and Heuristic across training](figures/dqn-validation-win-rates.svg)

![Top-ranked immediate wins and first-sequence moves across training](figures/dqn-tactical-rankings.svg)

### Spatial model on the holdout

On the 256-deal holdout, the final spatial checkpoints won 29.6% against Heuristic and 96.2% against Random after about 1.32 million learner decisions per seed. The final legacy checkpoints with immediate-win supervision won 26.4% and 95.5% after 1.54–1.55 million decisions. The final public-history checkpoints won 23.0% and 94.5% after 1.56–1.57 million decisions. [Spatial comparison config](../experiments/dqn-spatial-evaluation.json)

To separate reaching a winning position from converting it, each validation-selected checkpoint replayed the same holdout deals against Heuristic with one rule override. The policy played greedily until it had a legal winning move, then took it. Each arm played 1,536 games across seeds 42–44, with both seats per deal.

| Metric against Heuristic | Legacy supervised | Spatial |
| --- | ---: | ---: |
| Games with at least one legal winning move | 31.4% (482/1,536) | 33.1% (508/1,536) |
| Individual winning chances taken | 56.3% | 91.7% |
| Games won greedily when a winning move was available | 83.0% | 97.4% |
| Greedy win rate | 26.0% | 32.2% |

The spatial model converted a higher share of games with a winning chance by 14.5 percentage points (95% interval, +10.8 to +18.1). The difference in reaching those positions was +1.7 points (−1.2 to +4.6). The intervals use 10,000 bootstrap resamples of the 256 holdout deals with seed 20261124, keeping both seats and all three training seeds together for each deal.

### Spatial-global continuation

The spatial-global run for seed 42 resumed from episode 51,200 with `resume-dqn <run> --episodes 179200`. The continuation added 2,826,503 learner decisions. Evaluation used 256 deals from the temperature experiment, with shuffle seeds 12,000,000–12,000,255, policy seed 2042, and both seats per deal. The sweep sampled 29 of 141 checkpoints by learner-decision count. The starting checkpoint was also evaluated on the same panel. [Holdout config](../experiments/next-holdout.json)

| Checkpoint | Episode | Learner decisions | Win rate vs. Heuristic | Win rate vs. Random | Immediate wins ranked first | First sequences ranked first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start of continuation | 51,200 | 1,281,160 | 39.5% (202/512) | 97.5% | 78.1% | 72.2% |
| Highest sampled Heuristic win rate | 152,320 | 3,524,804 | 44.7% (229/512) | 97.3% | 78.7% | 70.8% |
| Final | 179,200 | 4,107,663 | 39.8% (204/512) | 97.9% | 74.4% | 75.7% |

The final checkpoint gained 0.4 percentage points against each opponent. The paired 95% intervals were −4.7 to +5.7 points against Heuristic and −1.2 to +2.0 against Random. The intervals use 10,000 bootstrap resamples of the deals with seed 20261129 and keep both seats together. The same deals were used to select and score the highest sampled checkpoint. The tactics columns use 352 immediate-win positions and 490 first-sequence positions.

![Seed-42 spatial-global holdout win rates across training](figures/dqn-spatial-global-continuation-win-rates.svg)

![Seed-42 spatial-global tactical rankings across training](figures/dqn-spatial-global-continuation-tactics.svg)

## Information set MCTS with frozen Double DQN

Greedy DQN and information set Monte Carlo tree search (ISMCTS) used the same seed-42 temperature checkpoint, `episode-148480.bpk`. Search samples the opponent hand and draw pile uniformly from unseen cards, uses greedy DQN for simulated opponent replies, and uses the frozen Q-values for action priors and leaf estimates. A 16-deal development panel compared 32 and 128 simulations per move. The 32-simulation budget won more games in both development matchups and was selected for the holdout, with a depth of two decisions for the searching player. [Search implementation](../crates/sequence-research/src/dqn/search.rs)

Each holdout deal was played twice with the policies swapping seats. Shuffle seeds ranged from 19,000,000 to 19,000,511, with an action limit of 512 and policy seeds 2090–2099 across the ten batches. The added 320 deals were evaluated after the initial 192. The 95% intervals use 10,000 bootstrap resamples with both seats kept together for each deal and bootstrap seed 20261125.

| Panel | ISMCTS wins vs. greedy DQN (95% CI) | ISMCTS wins vs. Heuristic | Greedy DQN wins vs. Heuristic | Gain vs. Heuristic (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Initial 192 deals | 58.6% (54.2–63.0%) | 42.4% | 29.4% | +13.0 pp (+7.6 to +18.2) |
| Added 320 deals | 63.3% (60.0–66.6%) | 40.8% | 28.8% | +12.0 pp (+7.7 to +16.3) |
| All 512 deals | **61.5% (58.9–64.2%)** | **41.4%** | **29.0%** | **+12.4 pp (+9.1 to +15.8)** |

The added panel reproduced the gains in both matchups for this checkpoint. In the serial head-to-head development run, the 32-simulation policy took 22.0 ms per decision at the median and 26.2 ms at the 95th percentile on CPU. Greedy DQN took 0.36 ms and 0.42 ms, respectively.

## Planned experiments

1. **Full-budget DQN vs. Double DQN.** Run seeds 42–44 using the [DQN preset](../experiments/dqn-mixed-full.json) and compare to the completed [Double DQN baseline](../experiments/double-dqn-mixed-full.json). Then consider a DQN batch with the same 0.1 tactical loss to complete a two-by-two comparison of target algorithm and supervision.
2. **Zeroed history control.** Train the public history model with `move_history` set to `zeroed`. Compare at matched learner-decision counts to measure the effect of public move history with the model dimensions held fixed.
3. **Older self-play checkpoints.** Train with a pool of older self-play checkpoints while keeping the Heuristic share at 20%. Evaluate generalization against a defense-heavy Heuristic and frozen checkpoints from other seeds.
4. **Stronger immediate-win loss.** In a copy of the [supervised preset](../experiments/double-dqn-immediate-win-full.json), set `immediate_win_loss_weight` to 0.2 and keep the margin and opponent mix fixed. Compare tactical ranking and unaided game win rates against the completed 0.1 runs.
