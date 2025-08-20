import numpy as np
from tqdm import tqdm
from .environment import Easy21


class SarsaLambda:
    def __init__(self, env=None, N0=100):
        self.env = env if env else Easy21()
        self.N0 = N0
        self.Q = np.zeros(
            (11, 22, 2)
        )  # dealer (1-10), player (1-21), actions (hit, stick)
        self.N = np.zeros((11, 22, 2))  # state-action visit counts
        self.Ns = np.zeros((11, 22))  # state visit counts

    def get_epsilon(self, state):
        dealer, player = state
        return self.N0 / (self.N0 + self.Ns[dealer, player])

    def choose_action(self, state):
        dealer, player = state
        epsilon = self.get_epsilon(state)

        if np.random.random() < epsilon:
            return np.random.randint(0, 2)  # random action
        else:
            return np.argmax(self.Q[dealer, player])

    def train(self, lam, num_episodes=1000, true_Q=None):
        mse_history = []

        for episode_idx in tqdm(range(num_episodes), desc=f"Sarsa(λ={lam})"):
            state = self.env.reset()
            dealer, player = state
            action_idx = self.choose_action(state)
            E = np.zeros((11, 22, 2))  # eligibility traces
            done = False

            while not done:
                # Take action
                action = "hit" if action_idx == 0 else "stick"
                next_state, reward, done = self.env.step(state, action)
                next_dealer, next_player = next_state

                # Choose next action
                next_action_idx = self.choose_action(next_state) if not done else 0

                # Update counts
                self.N[dealer, player, action_idx] += 1
                self.Ns[dealer, player] += 1

                # Calculate TD error
                if done:
                    target = reward
                else:
                    target = reward + self.Q[next_dealer, next_player, next_action_idx]

                delta = target - self.Q[dealer, player, action_idx]

                # Update eligibility traces
                E[dealer, player, action_idx] += 1

                # Update Q values and eligibility traces
                alpha = 1 / self.N[dealer, player, action_idx]
                self.Q += alpha * delta * E
                E *= lam

                # Move to next state
                state = next_state
                dealer, player = state
                action_idx = next_action_idx

            # Calculate MSE if true Q is provided
            if true_Q is not None:
                mse = np.mean((self.Q[1:11, 1:22] - true_Q[1:11, 1:22]) ** 2)
                mse_history.append(mse)

        return mse_history if true_Q is not None else None
