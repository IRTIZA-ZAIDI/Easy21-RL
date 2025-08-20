import numpy as np


class Easy21:
    def __init__(self):
        self.dealer_sum = 0
        self.player_sum = 0
        self.done = False

    def draw_card(self):
        value = np.random.randint(1, 11)  # value between 1-10
        color = np.random.choice(["red", "black"], p=[1 / 3, 2 / 3])
        return value if color == "black" else -value

    def reset(self):
        # Both start with a black card
        self.dealer_sum = np.random.randint(1, 11)
        self.player_sum = np.random.randint(1, 11)
        self.done = False
        return (self.dealer_sum, self.player_sum)

    def step(self, state, action):
        dealer_sum, player_sum = state

        if action == "hit":  # player hits
            card = self.draw_card()
            player_sum += card

            # Check if player goes bust
            if player_sum > 21 or player_sum < 1:
                return (dealer_sum, player_sum), -1, True

            return (dealer_sum, player_sum), 0, False

        else:  # player sticks - dealer's turn
            dealer_sum = self.play_dealer(dealer_sum)

            # Determine winner
            if dealer_sum > 21 or dealer_sum < 1:
                return (dealer_sum, player_sum), 1, True
            elif player_sum > dealer_sum:
                return (dealer_sum, player_sum), 1, True
            elif player_sum < dealer_sum:
                return (dealer_sum, player_sum), -1, True
            else:
                return (dealer_sum, player_sum), 0, True

    def play_dealer(self, dealer_sum):
        while dealer_sum < 17 and dealer_sum >= 1:
            card = self.draw_card()
            dealer_sum += card
        return dealer_sum
