def calculate_loss(log_probs, rewards, gamma=0.99):
    returns = []
    R = 0
    # Calculamos la serie geométrica de atrás hacia adelante
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)

    returns = torch.tensor(returns)
    # Normalización para estabilidad del gradiente
    returns = (returns - returns.mean()) / (returns.std() + 1e-9)

    policy_loss = []
    for log_prob, disc_return in zip(log_probs, returns):
        # Loss = -log_prob * Retorno_Acumulado
        policy_loss.append(-log_prob * disc_return)

    return torch.stack(policy_loss).sum()
