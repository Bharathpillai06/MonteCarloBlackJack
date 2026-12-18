# Blackjack Monte Carlo Control
 
On-policy Monte Carlo control for blackjack, written from scratch in Python. No Gymnasium; the environment is a small class in the same file. Built while working through Sutton & Barto chapter 5 (Monte Carlo methods).
 
## What it does
 
1. Simulates blackjack with the book's rules: infinite deck, dealer sticks on 17 or more.
2. Plays 500,000 hands with an epsilon-greedy policy (epsilon = 0.1).
3. After each hand, walks the episode backward, computes the return G, and updates Q(s, a) as the running average of every return seen for that state-action pair.
4. Plots the learned greedy policy (hit or stick) for every player sum and dealer card, with and without a usable ace.
 
## Requirements
 
```
pip install numpy matplotlib
```
 
## Run
 
```
python blackjack_mc.py
```
 
Takes about 30 to 60 seconds. For a quick test, change `episodes=500_000` to `50_000` in `train()`.
 
## State, actions, rewards
 
| | Value |
|---|---|
| State | `(player_sum, dealer_showing, usable_ace)`, sums 12 to 21, dealer 1 (ace) to 10 |
| Actions | `0` = stick, `1` = hit |
| Rewards | `+1` win, `0` draw, `-1` loss; `0` on every non-final step |
 
Sums below 12 are auto-hit in `reset()`, since hitting can't bust there.
 
## Code layout
 
- `Blackjack`: the environment. `reset()` deals a hand and returns the first state. `step(action)` returns `(next_state, reward, done)`.
- `train(env, episodes, epsilon)`: Monte Carlo control. Returns the Q table.
- `plot(Q)`: draws the greedy policy as two heatmaps (red = hit, blue = stick).
 
## Update rule
 
```
G = G + reward                 # gamma = 1
C[s][a] += 1
Q[s][a] += (G - Q[s][a]) / C[s][a]
```
 
The 1/C step size makes Q the exact sample mean of returns. Replace it with a constant `alpha` (for example 0.01) for constant-alpha MC.
 
## Results vs the book
 
The learned policy matches the general shape of Sutton & Barto Figure 5.2 but differs in a few close states (for example 16 vs dealer 10, and 18 vs 9 or 10 with a usable ace). Two reasons:
 
- Epsilon-greedy converges to the best epsilon-soft policy, not the true optimum.
- Usable-ace states are rare, so their estimates are noisier.
 
## Possible next steps
 
- Exploring starts (Monte Carlo ES), which the book uses for Figure 5.2
- Decaying epsilon
- Off-policy MC control with importance sampling
- Plot Q values instead of the policy (2x2 grid: hit/stick by usable ace)

 
