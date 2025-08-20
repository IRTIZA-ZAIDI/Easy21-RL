import numpy as np
from tqdm import tqdm
from .environment import Easy21


class LinearSarsaLambda:
    def __init__(self, env=None):
        self.env = env if env else Easy21()
        self.theta = np.zeros(36)  # 3*6*2 = 36 features

        # Define feature ranges
        self.dealer_ranges = [(1, 4), (4, 7), (7, 11)]
        self.player_ranges = [(1, 6), (4, 9), (7, 12), (10, 15), (13, 18), (16, 22)]
        self.actions = [0, 1]  # hit, stick

    def get_features(self, state, action):
        dealer, player = state
        features = np.zeros(36)

        for i, (d_low, d_high) in enumerate(self.dealer_ranges):
            for j, (p_low, p_high) in enumerate(self.player_ranges):
                for k, a in enumerate(self.actions):
                    idx = i * 12 + j * 2 + k
                    if (
                        d_low <= dealer < d_high
                        and p_low <= player < p_high
                        and a == action
                    ):
                        features[idx] = 1

        return features

    def Q_value(self, state, action):
        features = self.get_features(state, action)
        return np.dot(features, self.theta)

    def choose_action(self, state, epsilon=0.05):
        if np.random.random() < epsilon:
            return np.random.randint(0, 2)  # random action
        else:
            q_hit = self.Q_value(state, 0)
            q_stick = self.Q_value(state, 1)
            return 0 if q_hit > q_stick else 1

    def train(self, lam, num_episodes=1000, true_Q=None):
        mse_history = []
        alpha = 0.01

        for episode_idx in tqdm(range(num_episodes), desc=f"Linear Sarsa(λ={lam})"):
            state = self.env.reset()
            action_idx = self.choose_action(state)
            E = np.zeros(36)  # eligibility traces
            done = False

            while not done:
                # Take action
                action = "hit" if action_idx == 0 else "stick"
                next_state, reward, done = self.env.step(state, action)

                # Choose next action
                next_action_idx = self.choose_action(next_state) if not done else 0

                # Calculate TD error
                if done:
                    target = reward
                else:
                    target = reward + self.Q_value(next_state, next_action_idx)

                current_q = self.Q_value(state, action_idx)
                delta = target - current_q

                # Update eligibility traces
                features = self.get_features(state, action_idx)
                E = lam * E + features

                # Update theta
                self.theta += alpha * delta * E

                # Move to next state
                state = next_state
                action_idx = next_action_idx

            # Calculate MSE if true Q is provided
            if true_Q is not None:
                mse = 0
                count = 0
                for dealer in range(1, 11):
                    for player in range(1, 22):
                        for action in range(2):
                            true_val = true_Q[dealer, player, action]
                            approx_val = self.Q_value((dealer, player), action)
                            mse += (true_val - approx_val) ** 2
                            count += 1
                mse /= count
                mse_history.append(mse)

        return mse_history if true_Q is not None else None
