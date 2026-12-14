import numpy as np


class FixedMarkup:
    def __init__(self, markup):
        self.markup = float(markup)
        self.name = "last_price" if self.markup == 1.0 else f"fixed_markup_{self.markup:.2f}"

    def act(self, obs, explore=False):
        return self.markup * obs.ref_price if np.isfinite(obs.ref_price) else None


class EmpiricalBestMarkup:
    name = "empirical_best_markup"

    def act(self, obs, explore=False):
        if not np.isfinite(obs.ref_price):
            return None
        return obs.empirical_best_markup * obs.ref_price


class Scaler:
    """Standardise features with statistics of the TRAINING rows only."""

    def __init__(self, columns, static_matrix, static_columns):
        self.mean = np.zeros(len(columns))
        self.std = np.ones(len(columns))
        for k, c in enumerate(static_columns):
            j = columns.index(c)
            self.mean[j] = static_matrix[:, k].mean()
            sd = static_matrix[:, k].std()
            self.std[j] = sd if sd > 1e-12 else 1.0

    def __call__(self, x):
        return (x - self.mean) / self.std


class LinearQAgent:
    """Q(s, a) = w_a . [1, scaled features]; target = normalised one-step revenue.

    Normalised reward: revenue / (reference price x offered MW) = m x accepted share.
    Dividing by a quantity that depends on the state but not on the action leaves
    the best action of each state unchanged, and keeps daily (~10 CHF/MW) and
    weekly (~1000 CHF/MW) scales comparable.

    gamma = 0: in the daily-only setting our bids do not change future states
    (blocks never overlap, the market is exogenous), so maximising the yearly SUM
    of revenues is exactly maximising each expected revenue. This is a contextual
    bandit, the one-step special case of Q-learning, not a discounting choice.
    """

    def __init__(self, markups, n_features, scaler, *, learning_rate=0.01, l2=1e-4,
                 epsilon_start=0.3, epsilon_end=0.02, seed=0, lr_end_ratio=1.0,
                 reward_weighting="none", weight_scale=1.0, weight_clip=5.0, input_index=None):
        self.markups = np.asarray(markups, float)
        self.weights = np.zeros((len(self.markups), n_features + 1))
        self.scaler = scaler
        self.lr0, self.lr, self.l2 = learning_rate, learning_rate, l2
        self.lr_end_ratio = lr_end_ratio
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon = epsilon_start
        if reward_weighting not in ("none", "chf_at_stake"):
            raise ValueError(f"Unknown reward weighting: {reward_weighting}")
        self.reward_weighting = reward_weighting
        self.weight_scale, self.weight_clip = weight_scale, weight_clip
        # Optional subset of the observation vector this agent reads (several agents can
        # share one environment, each with its own features and scaler).
        self.input_index = None if input_index is None else np.asarray(input_index)
        self.rng = np.random.default_rng(seed)
        self.name = "linear_q_agent"

    def set_progress(self, fraction):
        """Schedules over training (fraction in [0, 1]): epsilon decays linearly, the
        learning rate geometrically from lr0 to lr0 * lr_end_ratio (1.0 = constant).
        Smaller late steps reduce the epoch-to-epoch oscillation of the policy."""
        self.epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * fraction
        self.lr = self.lr0 * self.lr_end_ratio ** fraction

    def sample_weight(self, chf_at_stake):
        """Weight of one experience in the update.

        'none': every auction counts equally in the normalised-reward fit.
        'chf_at_stake': an auction counts in proportion to reference price x offered MW,
        so approximation errors on expensive auctions (which make most of the CHF
        revenue) matter more. Normalised by the training mean and clipped for stability.
        """
        if self.reward_weighting == "none":
            return 1.0
        return float(min(chf_at_stake / self.weight_scale, self.weight_clip))

    def features(self, obs):
        x = obs.x if self.input_index is None else obs.x[self.input_index]
        return np.concatenate(([1.0], self.scaler(x)))

    def choose(self, obs, explore):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.markups)))
        q = self.weights @ self.features(obs)
        return int(np.flatnonzero(q == q.max())[0])

    def act(self, obs, explore=False):
        if not np.isfinite(obs.ref_price):
            return None
        self.last_action = self.choose(obs, explore)
        return self.markups[self.last_action] * obs.ref_price

    def update(self, phi, action, target, weight=1.0):
        error = target - self.weights[action] @ phi
        self.weights[action] += self.lr * (weight * error * phi - self.l2 * self.weights[action])
