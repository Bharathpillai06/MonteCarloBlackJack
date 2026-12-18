"""Monte Carlo control for blackjack"""
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


class Blackjack:
    def draw(self):
        return min(np.random.randint(1, 14), 10)

    def value(self, hand):
        total = sum(hand)
        usable = 1 in hand and total + 10 <= 21
        return (total + 10 if usable else total), usable

    def state(self):
        total, usable = self.value(self.player)
        return (total, self.dealer[0], usable)

    def reset(self):
        self.player = [self.draw(), self.draw()]
        self.dealer = [self.draw(), self.draw()]
        while self.value(self.player)[0] < 12:
            self.player.append(self.draw())
        return self.state()

    def step(self, action):
        if action == 1:  # hit
            self.player.append(self.draw())
            if self.value(self.player)[0] > 21:
                return self.state(), -1, True
            return self.state(), 0, False
        while self.value(self.dealer)[0] < 17:  # stick
            self.dealer.append(self.draw())
        p, d = self.value(self.player)[0], self.value(self.dealer)[0]
        if d > 21 or p > d:
            return self.state(), 1, True
        if p < d:
            return self.state(), -1, True
        return self.state(), 0, True


def train(env, episodes=500_000, epsilon=0.1):
    Q = defaultdict(lambda: np.zeros(2))
    C = defaultdict(lambda: np.zeros(2))
    for _ in range(episodes):
        state = env.reset()
        done = False
        trajectory = []
        while not done:
            if np.random.rand() < epsilon:
                action = np.random.randint(2)
            else:
                action = np.argmax(Q[state])
            next_state, reward, done = env.step(action)
            trajectory.append((state, action, reward))
            state = next_state

        G = 0
        for state, action, reward in reversed(trajectory):
            G += reward
            C[state][action] += 1
            Q[state][action] += (G - Q[state][action]) / C[state][action]
    return Q


def plot(Q):
    sums, dealers = range(12, 22), range(1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, ace in zip(axes, [False, True]):
        policy = np.array([[np.argmax(Q[(p, d, ace)]) for d in dealers] for p in sums])
        ax.imshow(policy, origin="lower", cmap="coolwarm",
                  extent=[0.5, 10.5, 11.5, 21.5], aspect="auto")
        ax.set_title(("Usable" if ace else "No usable") + " ace  (red = hit, blue = stick)")
        ax.set_xlabel("Dealer showing")
        ax.set_ylabel("Player sum")
        ax.set_xticks(list(dealers), ["A"] + list(range(2, 11)))
        ax.set_yticks(list(sums))
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    np.random.seed(0)
    env = Blackjack()
    Q = train(env)
    plot(Q)