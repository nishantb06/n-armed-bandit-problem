import numpy as np
import matplotlib.pyplot as plt

class Bandit:
    def __init__(self, n_arms=10):
        """
        Initialize a single n-armed bandit.
        
        Args:
            n_arms: Number of arms (actions) for the bandit
        """
        self.n_arms = n_arms
        # True values for each arm (hidden from the agent)
        self.q_true = np.random.randn(n_arms)
        # Which arm is optimal
        self.optimal_action = np.argmax(self.q_true)
        
    def pull(self, action):
        """
        Pull an arm and get a reward.
        
        Args:
            action: Index of the arm to pull (0 to n_arms-1)
            
        Returns:
            reward: The true value plus Gaussian noise
        """
        reward = self.q_true[action] + np.random.randn()
        return reward


class EpsilonGreedyAgent:
    def __init__(self, n_arms=10, epsilon=0.1):
        """
        Initialize an epsilon-greedy agent.
        
        Args:
            n_arms: Number of arms
            epsilon: Probability of exploration (0 for pure greedy)
        """
        self.n_arms = n_arms
        self.epsilon = epsilon
        # Estimated values for each arm
        self.Q = np.zeros(n_arms)
        # Count of how many times each arm has been pulled
        self.N = np.zeros(n_arms)
        
    def select_action(self):
        """
        Select an action using epsilon-greedy policy.
        
        Returns:
            action: Index of selected arm
        """
        if np.random.rand() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.n_arms)
        else:
            # Exploit: greedy action (break ties randomly)
            max_q = np.max(self.Q)
            best_actions = np.where(self.Q == max_q)[0]
            return np.random.choice(best_actions)
    
    def update(self, action, reward):
        """
        Update the estimate for the selected action.
        
        Args:
            action: The action that was taken
            reward: The reward that was received
        """
        self.N[action] += 1
        # Incremental average update
        self.Q[action] = self.Q[action] + (1.0 / self.N[action]) * (reward - self.Q[action])


def run_single_bandit(n_steps=1000, epsilon=0.1):
    """
    Run a single bandit experiment.
    
    Args:
        n_steps: Number of time steps to run
        epsilon: Exploration parameter
        
    Returns:
        rewards: Array of rewards at each step
        optimal_actions: Array of booleans indicating if optimal action was selected
    """
    bandit = Bandit(n_arms=10)
    agent = EpsilonGreedyAgent(n_arms=10, epsilon=epsilon)
    
    rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps, dtype=bool)
    
    for t in range(n_steps):
        # Select action
        action = agent.select_action()
        
        # Get reward
        reward = bandit.pull(action)
        
        # Update estimates
        agent.update(action, reward)
        
        # Record results
        rewards[t] = reward
        optimal_actions[t] = (action == bandit.optimal_action)
    
    return rewards, optimal_actions


def run_testbed(n_bandits=2000, n_steps=1000, epsilon=0.1):
    """
    Run the complete testbed with multiple bandits.
    
    Args:
        n_bandits: Number of independent bandit tasks
        n_steps: Number of time steps per bandit
        epsilon: Exploration parameter
        
    Returns:
        avg_rewards: Average reward at each time step (averaged over all bandits)
        pct_optimal: Percentage of optimal actions at each time step
    """
    all_rewards = np.zeros((n_bandits, n_steps))
    all_optimal = np.zeros((n_bandits, n_steps))
    
    print(f"Running {n_bandits} bandits with epsilon={epsilon}...")
    for i in range(n_bandits):
        if (i + 1) % 200 == 0:
            print(f"  Completed {i + 1}/{n_bandits} bandits")
        
        rewards, optimal_actions = run_single_bandit(n_steps, epsilon)
        all_rewards[i] = rewards
        all_optimal[i] = optimal_actions
    
    # Average across all bandits
    avg_rewards = np.mean(all_rewards, axis=0)
    pct_optimal = np.mean(all_optimal, axis=0) * 100
    
    return avg_rewards, pct_optimal


# Run the testbed with different epsilon values
if __name__ == "__main__":
    n_bandits = 2000
    n_steps = 1000
    epsilons = [0, 0.01, 0.1]
    
    results = {}
    for eps in epsilons:
        avg_rewards, pct_optimal = run_testbed(n_bandits, n_steps, eps)
        results[eps] = (avg_rewards, pct_optimal)
    
    # Create the plots (matching Figure 2.1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Plot 1: Average Reward
    for eps in epsilons:
        avg_rewards, _ = results[eps]
        if eps == 0:
            label = 'greedy (ε = 0)'
        else:
            label = f'ε = {eps}'
        ax1.plot(avg_rewards, label=label, linewidth=2)
    
    ax1.set_xlabel('Steps', fontsize=12)
    ax1.set_ylabel('Average Reward', fontsize=12)
    ax1.set_title('Average Reward vs Steps', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, n_steps])
    
    # Plot 2: % Optimal Action
    for eps in epsilons:
        _, pct_optimal = results[eps]
        if eps == 0:
            label = 'greedy (ε = 0)'
        else:
            label = f'ε = {eps}'
        ax2.plot(pct_optimal, label=label, linewidth=2)
    
    ax2.set_xlabel('Steps', fontsize=12)
    ax2.set_ylabel('% Optimal Action', fontsize=12)
    ax2.set_title('Optimal Action Selection vs Steps', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, n_steps])
    ax2.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig('bandit_testbed.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print final statistics
    print("\nFinal Results (at step 1000):")
    print("-" * 50)
    for eps in epsilons:
        avg_rewards, pct_optimal = results[eps]
        print(f"ε = {eps:4.2f}: Avg Reward = {avg_rewards[-1]:6.3f}, % Optimal = {pct_optimal[-1]:5.1f}%")