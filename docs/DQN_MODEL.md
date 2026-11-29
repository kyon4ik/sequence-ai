# DQN model architecture

DQN and Double DQN use the same convolutional Q-network. It encodes the board from the acting player's perspective, combines that encoding with card and game-state features, and predicts one Q-value for each of 528 action slots. The algorithms differ in how they compute the next-state training target. DQN takes the maximum legal Q-value from the target network. Double DQN selects the legal action with the online network and evaluates it with the target network. [Network implementation](../crates/sequence-research/src/dqn/model.rs) · [Training implementation](../crates/sequence-research/src/dqn/training.rs)

## Inputs

Each observation comes from the acting player's view. The board, their own hand, public discards, and public game-state information form the inputs. The opponent's hand contributes only its size, and the draw pile contributes only its size. [Observation encoding](../crates/sequence-research/src/dqn/observation.rs)

### Board tensor

The board has shape `[5, 10, 10]` per observation, with rows and columns in board order.

| Channel | Value at each square |
| --- | --- |
| 0 | Acting player's chip indicator |
| 1 | Opponent's chip indicator |
| 2 | Membership in any claimed sequence of the acting player |
| 3 | Membership in any claimed sequence of the opponent |
| 4 | Number of copies of the square's printed card in the acting player's hand, divided by two |

The four free corners are set to 1 in both chip channels and 0 in the other three channels.

### Context vector

The base context vector has 162 features in the following order.

| Features | Encoding |
| --- | --- |
| 0–51 | Counts of each of the 52 card identities in the acting player's hand, divided by two |
| 52–103 | Acting player's discard counts in the same format |
| 104–155 | Opponent's discard counts in the same format |
| 156–157 | Acting player's and opponent's claimed sequence counts, each divided by two |
| 158 | Opponent's hand size divided by 7 |
| 159 | Draw pile size divided by 104 |
| 160 | Consecutive passes divided by 3 |
| 161 | Indicator that a dead-card exchange is legal |

Each card-count block is ordered by suit (clubs, diamonds, hearts, spades), then by rank (ace through ten, queen, king, jack). [Card definitions](../crates/sequence-game/src/card.rs)

### Optional opponent move history

The default `disabled` mode uses the 162 base features. The `opponent` mode appends the opponent's four most recent public card plays, newest first. Each slot contains a 52-way one-hot card identity and a 100-way one-hot board target in row-major order. Empty slots are all zeros. These four slots add 608 features, bringing the context vector to 770. The `zeroed` control keeps the 770-feature input and fills the history slots with zeros. [Public play tracking](../crates/sequence-game/src/game.rs) · [History training preset](../experiments/double-dqn-history-full.json)

## Layers

Shapes below are per observation. The three convolutions use 3 × 3 kernels, stride 1, and one square of zero padding on each side, so they preserve the 10 × 10 spatial dimensions.

| Stage | Output shape | Activation |
| --- | --- | --- |
| Convolution 1, 5 → 32 channels | `[32, 10, 10]` | ReLU |
| Convolution 2, 32 → 32 channels | `[32, 10, 10]` | ReLU |
| Convolution 3, 32 → 32 channels | `[32, 10, 10]` | ReLU |
| Flatten board and concatenate context | `[3362]` by default or `[3970]` with history slots | |
| Fully connected hidden layer | `[128]` | ReLU |
| Fully connected output layer | `[528]` | Linear |

The default network has 518,544 trainable parameters, including biases. Both history modes have 596,368.

## Output and action selection

The output tensor has shape `[batch_size, 528]`. Each entry is a raw Q-value estimate of the discounted return for taking that action in the current observation. The output layer applies no softmax. [Action encoding](../crates/sequence-research/src/dqn/observation.rs)

| Output indices | Action slots |
| --- | --- |
| 0–95 | Play the ordinary card printed on a target square |
| 96–479 | Play a jack at a target square, with a block of 96 squares for each suit in clubs, diamonds, hearts, spades order |
| 480–527 | Exchange a dead ordinary card, with a block of 12 ranks per suit in the same suit and rank order as the context counts, omitting jacks |

Within each play block, target squares are in row-major order with the four free corners skipped. Greedy play selects the highest-scoring legal action and breaks ties by choosing the lower output index. Temperature sampling, when configured, uses only legal actions. A forced pass bypasses the network because pass has no output slot. [Action selection](../crates/sequence-research/src/dqn/model.rs)
