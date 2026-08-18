from Juego.action_state import ActionState


class AIController:
    def __init__(self, policy_fn=None):
        self.policy_fn = policy_fn

    def set_policy(self, policy_fn):
        self.policy_fn = policy_fn

    def get_action(self, raw_output=None):
        if raw_output is not None:
            return self._parse_output(raw_output)
        if self.policy_fn:
            return self._parse_output(self.policy_fn())
        return ActionState.none()

    def _parse_output(self, output):
        if hasattr(output, '__len__') and len(output) >= 3:
            return ActionState(
                left=bool(output[0] > 0.5),
                right=bool(output[1] > 0.5),
                jump=bool(output[2] > 0.5),
            )
        if isinstance(output, int):
            action_map = {
                0: ActionState(left=True),
                1: ActionState(right=True),
                2: ActionState(jump=True),
                3: ActionState(right=True, jump=True),
            }
            return action_map.get(output, ActionState.none())
        return ActionState.none()

    def reset(self):
        pass
