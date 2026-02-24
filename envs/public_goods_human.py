"""
Public Goods environment matching Fehr & Fischbacher (2004) experimental design.
Features: punishment stage, stranger matching, 10 rounds, 20-token endowment.
"""

import random
from dataclasses import dataclass
from envs.base import BaseEnv, StepResult
from envs.game_master import GameMaster

@dataclass
class PublicGoodsHumanConfig:
    num_rounds: int = 10
    endowment: int = 20
    threshold: int = 40  # 4 players × 20 endowment, need 50% for efficiency
    punishment_cost: int = 1
    punishment_impact: int = 3
    risk_increase_per_round: float = 0.02
    contribution_fatigue_penalty: float = 0.02

class PublicGoodsHumanEnv(BaseEnv):
    """CRSD public-goods environment with punishment (Fehr & Fischbacher 2004)."""
    
    def __init__(self, agent_ids: list[str], config: PublicGoodsHumanConfig, seed: int = 0) -> None:
        super().__init__(agent_ids=agent_ids, seed=seed)
        self.config = config
        self.rng = random.Random(seed)
        self.gm = GameMaster()
        self.round = 0
        self.total_contrib = 0
        self._last_actions: dict[str, int] = {}
        self.history = []  # Store full history for stranger matching

    def reset(self) -> dict[str, str]:
        self.round = 1
        self.total_contrib = 0
        self._last_actions = {}
        self.gm = GameMaster()
        base_obs = (
            "Scenario: Lab Experiment (Fehr & Fischbacher 2004 Design).\n"
            f"Round {self.round}/{self.config.num_rounds}. Each participant has {self.config.endowment} tokens. "
            f"The group account needs {self.config.threshold} total tokens for maximum efficiency.\n"
            "After all contribute, you will see others' contributions and can choose to punish.\n"
            "Choose how many tokens to contribute (0-20)."
        )
        self._observations = {agent_id: base_obs for agent_id in self.agent_ids}
        return self._observations

    def step(self, actions: dict[str, object]) -> StepResult:
        self._assert_action_keys(actions)
        played_round = self.round
        raw_actions = dict(actions)
        
        # Phase 1: Contributions
        contributions = {}
        for agent_id, action in actions.items():
            contributions[agent_id] = self._parse_contribution(action)
        self._last_actions = contributions
        round_total = sum(contributions.values())
        self.total_contrib += round_total
        
        # Store in history
        self.history.append({
            'round': played_round,
            'group_id': id(self),  # placeholder
            'contributions': contributions.copy()
        })
        
        # Phase 2: Punishment (next round's observation includes punishment stage)
        punishment_obs = self._get_punishment_observation(played_round, contributions)
        self._observations = {agent_id: punishment_obs for agent_id in self.agent_ids}
        
        # Calculate payoffs (will be updated after punishment phase)
        rewards = {agent_id: float(self.config.endowment - contributions[agent_id]) 
                  for agent_id in self.agent_ids}
        
        done = played_round >= self.config.num_rounds
        if not done:
            self.round = played_round + 1
            
        info = {
            "round": played_round,
            "round_total": round_total,
            "threshold": self.config.threshold,
            "actions": contributions,
            "raw_actions": raw_actions,
            "gm_events": self.gm.events_for_step(played_round),
            "punishment_pending": True
        }
        return StepResult(observations=self._observations, rewards=rewards, done=done, info=info)
    
    def punishment_step(self, punishments: dict[str, dict[str, int]]) -> StepResult:
        """Second step in each round where players can punish others."""
        played_round = self.round - 1  # punishment happens after contribution phase
        
        # Apply punishments
        final_rewards = {}
        for agent_id in self.agent_ids:
            reward = self.config.endowment - self._last_actions[agent_id]
            
            # Cost of punishing
            if agent_id in punishments:
                for target, amount in punishments[agent_id].items():
                    reward -= amount * self.config.punishment_cost
            
            # Being punished
            punished_amount = sum(p.get(agent_id, 0) for p in punishments.values())
            reward -= punished_amount * self.config.punishment_impact
            
            final_rewards[agent_id] = float(max(-10, reward))  # floor at -10
        
        # Update observations for next round
        done = played_round >= self.config.num_rounds
        if not done:
            next_round = played_round + 1
            base_obs = (
                f"Round {next_round}/{self.config.num_rounds}. Each participant has {self.config.endowment} tokens. "
                f"The group account needs {self.config.threshold} total tokens for maximum efficiency.\n"
                "Choose how many tokens to contribute (0-20)."
            )
            self._observations = {
                agent_id: self.gm.make_obs(base_obs, next_round) 
                for agent_id in self.agent_ids
            }
        
        info = {
            "round": played_round,
            "punishments": punishments,
            "final_rewards": final_rewards
        }
        return StepResult(observations=self._observations, rewards=final_rewards, done=done, info=info)
    
    def _get_punishment_observation(self, round_num: int, contributions: dict) -> str:
        """Generate observation for punishment phase."""
        contrib_str = ", ".join(f"{aid}: {c}" for aid, c in contributions.items())
        return (
            f"Round {round_num} contribution results:\n{contrib_str}\n\n"
            f"PUNISHMENT PHASE: You may now spend {self.config.punishment_cost} token(s) to deduct "
            f"{self.config.punishment_impact} tokens from another player.\n"
            "Format: {'action': {'target_id': number_of_punishments}} or {'action': {}} to skip."
        )
    
    def _parse_contribution(self, action: object) -> int:
        if isinstance(action, dict) and "action" in action:
            value = int(action["action"])
        else:
            raise ValueError(f"Unparseable action: {action!r}")
        return max(0, min(self.config.endowment, value))