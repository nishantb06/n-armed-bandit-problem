# N-armed bandit problem

Imagine there is a slot machine with 10 levers. Each lever has an expected reward that we get over time. Each lever has a different reward which we as a player do not know. Our job is to maximise the rewards we get over 1000 pulls. At each pull would you choose to pull a lever that has given you the maximum reward till now or would you explore and choose to pull a lever randomly, so as to better judge the expected reward from the lever ?

Here one machine = one bandit. To get statistically meaningfull results, we are running the experiment on 2000 Machines and plotting the results. The epsilon indicates the percentage of times we are choosing to "explore" that is choose an arm at random to make a better estimate of that levers actual reward.

These results replicate the results from the [Sutton and Barto RL book](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf), chapter 2

![bandit_graph](bandit_testbed.png)

## Setting up each bandit problem

For each of the 2000 bandits:
- Each bandit has 10 actions (arms)
- For each action `a`, there's a true value `q(a)` 
- These true values `q(a)` are drawn from a **normal distribution with mean 0 and variance 1**
- So some actions will have positive true values, some negative, and they'll vary around 0

## How rewards work

When you actually select an action `At` at time step `t`:
- You get a reward `Rt` that equals: **q(At) + noise**
- The noise is also from a **normal distribution with mean 0 and variance 1**
- This means the reward is **stochastic** (random) - even the best action doesn't always give the highest reward on every pull

The key insight: the true value `q(a)` represents the **expected** (average) reward for that action, but any single pull gives you that expected value plus random noise.

## Running the experiment

For each bandit:
1. Start with some initial estimates of the action values
2. Run your algorithm (greedy or ε-greedy) for **1000 time steps**
3. At each step, select an action based on your strategy, observe the reward, and update your estimates

## Evaluating performance

After running all 2000 bandits through 1000 steps each:
- **Average across all 2000 bandits** to see how the algorithm performs at each time step
- This gives you smooth curves showing how performance improves with experience
- You can compare different methods (greedy vs ε-greedy) on the same testbed

## Difference between true values and estimates
**estimated values**:

###  Two sets of values

1. **True values q(a)**: These are the "ground truth" for each arm, drawn once from a Gaussian (mean 0, variance 1) when you create the bandit. These stay **fixed** throughout the experiment. You don't know these - they're hidden from your algorithm.

2. **Estimated values Q(a)**: These are your algorithm's current best guesses about what the true values are. You initialize these (commonly to 0, or optimistically to higher values). These get **updated** as you learn.

###  How it works

1. You select an arm based on your **estimated values Q(a)** (greedily pick the highest Q, or with ε-greedy occasionally explore)

2. You pull that arm and get a reward: **Rt = q(At) + noise**, where q(At) is the true (hidden) value and noise is random

3. You use this observed reward to **update your estimate** Q(At)

###  Updating the estimate

The most common update rule is the **incremental average**:

**Q_new(At) = Q_old(At) + (1/n) × [Rt - Q_old(At)]**

Where:
- `n` is the number of times you've pulled arm At so far
- `Rt` is the reward you just received
- `Rt - Q_old(At)` is the "error" between what you got and what you expected

This gradually moves your estimate toward the average of all rewards you've seen from that arm, which converges toward the true value q(At).
