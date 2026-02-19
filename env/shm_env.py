# Gym-like RL environment
import gym
from gym import spaces
import numpy as np

from env.action_model import ActionModel
from env.deterioration import DeteriorationModel
from env.observations import ObservationModel
from env.reward import RewardModel
from beam.stiffness import assemble_K
from beam.mass import assemble_M

class SHMEnv(gym.Env):
    def __init__(self,config):
        super(SHMEnv,self).__init__()
        # Initialize components
        self.action_model = ActionModel()
        self.deterioration_model = DeteriorationModel(**config['deterioration_params'])
        self.reward_model = RewardModel(**config['reward_params'])

        # Beam properties
        self.A = config['beam_params']['A']
        self.L_e = config['beam_params']['L_e']
        self.N = config['beam_params']['N']
        self.rho = config['beam_params']['rho']

        # Initial health state (Young's modulus)
        self.E0 = config['beam_params']['E0']
        self.E = self.E0
        self.t = 0
        # Define action and observation spaces
        self.action_space = spaces.Discrete(3) # 3 actions: 0,1,2
        self.observation_space = spaces.Box(low = 0,high = np.inf,shape = (1,)) # DSF value
        # External forces
        self.F = config['beam_params']['F']

    def step(self,action):
        # Apply action
        if action != 0: #if not do nothing
            self.E = self.action_model.apply_action(self.E,action)

        if action == 0: # if do nothing
            deterioration = self.deterioration_model.natural_deterioration_step(self.t,1,self.E)
            self.E = self.E + deterioration
        # Assemble stiffness and mass matrices
        K = assemble_K (self.E,self.A,self.L_e,self.N)
        M = assemble_M (self.rho,self.A,self.L_e,self.N)

        # Get observations (DSF)
        dsf = self.observation_model.get_dynamic_observation(K,M,self.F,0)
        observation = np.array([dsf])

        # Calculate reward
        reward = self.reward_model.calculate_reward(action,self.E,dsf)

        # Check if done (structure failed)
        done = self.E < (0.5 * self.E0) # Assume failure condition
        # Update time
        self.t += 1
        info = {'health':self.E,'time':self.t}
        return observation, reward, done, info
    def reset(self):
        # Reset to initial state
        self.E = self.E0
        self.t = 0
        # Get initial observation
        K = assemble_K(self.E,self.A,self.L_e,self.N)
        M = assemble_M(self.rho,self.A,self.L_e,self.N)
        dsf = self.observation_model.get_dynamic_observation(K,M,self.F,0)
        observation = np.array([dsf])
        return observation






