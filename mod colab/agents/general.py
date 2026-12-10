import torch


def calculate_loss(log_probs, rewards, gamma=0.99, device=None, entropy=None, entropy_coef=0.01):
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)

    if device is None:
        device = log_probs[0].device if len(log_probs) > 0 else torch.device("cpu")
    returns = torch.tensor(returns, device=device, dtype=torch.float32)
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)
    else:
        returns = returns - returns.mean()

    policy_loss = []
    for log_prob, disc_return in zip(log_probs, returns):
        policy_loss.append(-log_prob * disc_return)

    loss = torch.stack(policy_loss).sum()
    if entropy is not None:
        loss = loss - entropy_coef * entropy
    return loss
