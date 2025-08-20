import numpy as np
from tqdm import tqdm
from .environment import Easy21


class MonteCarloControl:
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

    def run_episode(self):
        state = self.env.reset()
        dealer, player = state
        episode = []
        done = False

        while not done:
            action_idx = self.choose_action(state)
            action = "hit" if action_idx == 0 else "stick"

            next_state, reward, done = self.env.step(state, action)
            episode.append((state, action_idx, reward))
            state = next_state

        return episode

    def train(self, num_episodes=1000000):
        for _ in tqdm(range(num_episodes), desc="MC Training"):
            episode = self.run_episode()
            G = 0

            # Process episode in reverse
            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]
                dealer, player = state
                G += reward  # no discounting (γ=1)

                # First visit MC
                if (state, action) not in [(s, a) for s, a, _ in episode[:t]]:
                    self.N[dealer, player, action] += 1
                    self.Ns[dealer, player] += 1

                    alpha = 1 / self.N[dealer, player, action]
                    self.Q[dealer, player, action] += alpha * (
                        G - self.Q[dealer, player, action]
                    )

    def get_value_function(self):
        V = np.zeros((11, 22))
        for dealer in range(1, 11):
            for player in range(1, 22):
                V[dealer, player] = np.max(self.Q[dealer, player])
        return V
