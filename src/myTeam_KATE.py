# KATE GALVIN

from captureAgents import CaptureAgent
import random, time, util
import game
import json
from collections import defaultdict
import os 

##################
# Game Constants #
##################

TRAINING = True # <--- SET TO TRUE for the training run
# STABILIZED: Uses the simple relative path. File is saved/loaded 
# from the directory where python capture.py is executed.
WEIGHT_PATH = 'weights_KATE.json' 

# Hyperparameters used during training (kept for reference)
# ALPHA remains at 0.001 for stability.
ALPHA = 0.001 
DISCOUNT = 0.98
EPSILON = 0.20
EPSILON_DECAY = 0.9999
START_PUSH_EPISODES = 20
CARRY_LIMIT = 5
NUM_PARTICLES = 100 
EXPLORATION_THRESHOLD = 5
EXPLORATION_BONUS = 0.5

# Reward attenuation constant: Rewards larger than this magnitude will be scaled down
# Used to prevent sparse rewards (like +/-1.0) from overwhelming dense reward attribution.
SPARSE_REWARD_ATTENUATION = 0.5 

#################
# Team creation #
#################

def createTeam(firstIndex, secondIndex, isRed):
  """
  This function should return a list of two agents that will form the
  team, initialized using firstIndex and secondIndex as their agent
  index numbers.
  """
  return [
    OffensiveAgent(firstIndex),
    DefensiveAgent(secondIndex)
  ]


##########
# Agents #
##########

class ApproximateQAgent(CaptureAgent):
  """
  A Q-Learning agent that learns weights for features, using reward splitting.
  """
  def __init__(self, index):
    CaptureAgent.__init__(self, index)
    self.weights_positive = util.Counter()
    self.weights_negative = util.Counter()
    self.alpha = ALPHA
    self.discount = DISCOUNT
    self.epsilon = EPSILON
    self.lastState = None
    self.lastAction = None
    self.lastChosenAction = None
    self.episodesSoFar = 0
    # Tool: Exploration Function tracking
    self.action_counts = util.Counter()
    self.EXPLORATION_THRESHOLD = EXPLORATION_THRESHOLD
    self.EXPLORATION_BONUS = EXPLORATION_BONUS
    self.isRed = None # Initialize attribute


  def registerInitialState(self, gameState):
    """
    Initialize weights, parameters, and other variables.
    """
    self.start = gameState.getAgentPosition(self.index)
    CaptureAgent.registerInitialState(self, gameState)
    self.totalFood = len(self.getFood(gameState).asList()) + len(self.getFoodYouAreDefending(gameState).asList())
    self.numOpponents = len(self.getOpponents(gameState))
    
    self.isRed = gameState.isOnRedTeam(self.index)
    
    self.loadWeights()
    
  def getTeammateIndex(self):
      """Returns the index of the other agent on the team."""
      team_indices = self.getTeam(self.getCurrentObservation())
      return [i for i in team_indices if i != self.index][0]


  def loadWeights(self):
    """
    Restore full load logic. Load weights from a JSON file.
    """
    try:
      with open(WEIGHT_PATH, 'r') as f:
        weights = json.load(f)
        self.weights_positive = util.Counter(weights.get('positive', {}))
        self.weights_negative = util.Counter(weights.get('negative', {}))
      if TRAINING:
        print(f"Weights loaded from {WEIGHT_PATH}")
    except (IOError, json.JSONDecodeError):
      if TRAINING:
        print("No weights file found. Starting with empty weights.")


  def saveWeights(self):
    """
    Restore full save logic. Save weights to a JSON file.
    """
    # Convert Counter objects to dicts for JSON serialization
    weights = {
      'positive': dict(self.weights_positive),
      'negative': dict(self.weights_negative)
    }
    try:
        with open(WEIGHT_PATH, 'w') as f:
          json.dump(weights, f)
        
        if TRAINING:
            # Keep this print for confirmation
            print(f"Weights saved successfully to {WEIGHT_PATH}")
            
    except IOError as e:
        if TRAINING:
            print(f"ERROR: Could not save weights to {WEIGHT_PATH}. Check directory permissions. Details: {e}")
        pass


  def getExplorationBonus(self, state, action):
    """
    Returns an exploration bonus (Optimistic Sampling). Only relevant if TRAINING is True.
    """
    if not TRAINING:
        return 0.0

    pos = state.getAgentPosition(self.index)
    state_action_key = (pos, action) 
    
    if self.action_counts[state_action_key] < self.EXPLORATION_THRESHOLD:
        return self.EXPLORATION_BONUS
    return 0.0

  def getQValue(self, state, action):
    """
    Compute the Q-value for a state-action pair using reward splitting.
    """
    features = self.getFeatures(state, action)
    q_positive = features * self.weights_positive
    q_negative = features * self.weights_negative
    q_value = q_positive + q_negative
    
    # Exploration Bonus is only calculated if TRAINING=True
    if TRAINING:
        q_value += self.getExplorationBonus(state, action)
    
    return q_value

  def computeValueFromQValues(self, state):
    """
    Returns max_action Q(state,action)
    """
    legalActions = state.getLegalActions(self.index)
    if not legalActions:
      return 0.0
    return max([self.getQValue(state, action) for action in legalActions])

  def computeActionFromQValues(self, state):
    """
    Compute the best action to take in a state.
    """
    legalActions = state.getLegalActions(self.index)
    if not legalActions:
      return None

    best_actions = []
    max_q = -float('inf')

    for action in legalActions:
      q_val = self.getQValue(state, action)
      if q_val > max_q:
        max_q = q_val
        best_actions = [action]
      elif q_val == max_q:
        best_actions.append(action)

    if not best_actions:
        return random.choice(legalActions)
        
    return random.choice(best_actions) # Break ties randomly

  def chooseAction(self, gameState):
    """
    Choose an action using epsilon-greedy strategy and perform weight update (only if TRAINING).
    """
    # 1. Update weights from the last transition if in training mode
    if self.lastState is not None and TRAINING:
        reward = self.getReward(self.lastState, self.lastAction, gameState)
        self.update(self.lastState, self.lastAction, gameState, reward)

    # 2. Select the next action
    legalActions = gameState.getLegalActions(self.index)
    action = None
    if legalActions:
      # Epsilon-greedy exploration only happens if TRAINING is True
      if util.flipCoin(self.epsilon) and TRAINING:
        action = random.choice(legalActions) # Exploration
      else:
        action = self.computeActionFromQValues(gameState) # Exploitation (using learned weights)

    # 3. Store current state and action for the *next* update (only relevant if TRAINING)
    if TRAINING and action is not None:
        pos = gameState.getAgentPosition(self.index)
        self.action_counts[(pos, action)] += 1
        
    self.lastState = gameState
    self.lastAction = action
    self.lastChosenAction = action

    # 4. Decay Epsilon (only if TRAINING)
    if TRAINING:
        self.epsilon = max(0.01, self.epsilon * EPSILON_DECAY)

    return action

  def getFeatures(self, state, action):
    """
    Base features (only bias). Child classes must override.
    """
    features = util.Counter()
    features['bias'] = 1.0 

    return features

  def getSuccessor(self, gameState, action):
    """
    Finds the next successor which is a grid position (location tuple).
    Handles illegal "stay-put" moves.
    """
    successor = gameState.generateSuccessor(self.index, action)
    pos = successor.getAgentState(self.index).getPosition()
    if pos != util.nearestPoint(pos):
      return successor.generateSuccessor(self.index, action)
    else:
      return successor

  def getReward(self, state, action, nextState):
      """
      Calculate the reward for a transition. This base reward is kept minimal.
      """
      reward = 0.0

      # General Penalties
      if action == game.Directions.STOP:
          reward -= 0.02 
      
      if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]:
          reward -= 0.01

      # Exploration Push (Only active during the first START_PUSH_EPISODES if TRAINING is True)
      if TRAINING and self.episodesSoFar < START_PUSH_EPISODES:
          myState = state.getAgentState(self.index)
          nextMyState = nextState.getAgentState(self.index)
          current_dist_to_start = self.getMazeDistance(myState.getPosition(), self.start)
          next_dist_to_start = self.getMazeDistance(nextMyState.getPosition(), self.start)

          if next_dist_to_start > current_dist_to_start:
              reward += 0.02 
          elif next_dist_to_start < current_dist_to_start and current_dist_to_start < 5:
              reward -= 0.02 
      
      return reward

  def update(self, state, action, nextState, reward):
    """
    Update weights based on the transition. Includes reward attenuation for stability.
    """
    features = self.getFeatures(state, action)
    old_value = self.getQValue(state, action)
    future_value = self.computeValueFromQValues(nextState)
    difference = (reward + self.discount * future_value) - old_value

    # --- REWARD ATTENUATION FIX ---
    # Temporarily scale down large sparse rewards to prevent large jumps in Q-value estimation,
    # which leads to over-attributed feature blame/credit.
    if abs(reward) > SPARSE_REWARD_ATTENUATION and SPARSE_REWARD_ATTENUATION > 0:
        scaling_factor = SPARSE_REWARD_ATTENUATION / abs(reward)
        reward_attenuated = reward * scaling_factor
        
        # Recalculate difference using the attenuated reward
        difference = (reward_attenuated + self.discount * future_value) - old_value


    # Determine if we are updating the defensive agent with a negative reward (i.e., food lost)
    is_defensive_agent = isinstance(self, DefensiveAgent)

    # Apply Reward Splitting: Update w+ if positive, w- if negative
    for feature, value in features.items():
        if value < 0:
            continue
            
        if difference >= 0:
            # Positive outcome: Update positive weights (w+)
            self.weights_positive[feature] += self.alpha * difference * value
            self.weights_positive[feature] = max(-1.0, min(1.0, self.weights_positive[feature]))
        else:
            # Negative outcome: Update negative weights (w-)
            
            # --- FEATURE MASKING LOGIC (Applied only to defensive agent penalties) ---
            if is_defensive_agent and feature in ['invaderProximity_chase', 'invaderProximity_filter']:
                 # Skip update for these features on negative outcome
                 continue 
            
            self.weights_negative[feature] += self.alpha * difference * value
            self.weights_negative[feature] = max(-1.0, min(1.0, self.weights_negative[feature]))

  def final(self, state):
    "Called at the end of each game."
    self.episodesSoFar += 1
    if TRAINING:
        self.saveWeights()
    CaptureAgent.final(self, state)

class OffensiveAgent(ApproximateQAgent):
  """
  Agent 1: Offensive Raider, focuses on collecting food and returning home.
  """
  def getFeatures(self, state, action):
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    
    # === General/Safety Features ===
    features['bias'] = ApproximateQAgent.getFeatures(self, state, action)['bias']
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_index = self.getTeammateIndex()
    teammate_state = successor.getAgentState(teammate_index)
    teammate_pos = teammate_state.getPosition()
    if teammate_pos is not None:
        teammate_dist = self.getMazeDistance(myPos, teammate_pos)
        if teammate_dist > 0: features['teammateDistance'] = 1.0 / teammate_dist 
        features['teammateCarryingFood'] = 1.0 if teammate_state.numCarrying > 0 else 0.0
        features['teammateOnDefense'] = 1.0 if not teammate_state.isPacman else 0.0

    enemies = [successor.getAgentState(i) for i in self.getOpponents(successor)]
    invaders = [a for a in enemies if a.isPacman and a.getPosition() != None]
    if not myState.isPacman and len(invaders) > 0:
        return DefensiveAgent.getFeatures(self, state, action)

    visible_opponents = [successor.getAgentState(o) for o in self.getOpponents(successor) if successor.getAgentState(o).getPosition() is not None]
    threatening_ghosts = [a for a in visible_opponents if not a.isPacman and a.scaredTimer == 0]
    is_threatened = len(threatening_ghosts) > 0
    
    if is_threatened:
        ghost_dists = [self.getMazeDistance(myPos, a.getPosition()) for a in threatening_ghosts]
        min_ghost_dist = min(ghost_dists)
        if min_ghost_dist <= 5: 
            features['ghostProximity_threat'] = 1.0 / min_ghost_dist
            
    # CRITICAL FIX 3: Disable offensive features if threatened to resolve attribution problem on death
    if is_threatened and myState.isPacman:
        food_active = False
        capsule_active = False
    else:
        food_active = True
        capsule_active = True

    # --- OFFENSIVE LOGIC ---
    foodList = self.getFood(successor).asList()
    if len(foodList) > 0 and food_active:
        minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
        if minDistance > 0: features['distanceToClosestFood'] = 1.0 / minDistance
    if len(self.getFood(state).asList()) > len(foodList) and food_active: features['eatsFood'] = 1.0
            
    features['numCarrying'] = float(myState.numCarrying) / CARRY_LIMIT

    should_return = myState.numCarrying >= 1 
    if should_return:
        dist_to_start = self.getMazeDistance(myPos, self.start)
        if dist_to_start > 0: features['distanceToStart_carrying'] = 1.0 / dist_to_start 
        else: features['distanceToStart_carrying'] = 1.0
            
    scared_ghosts = [a for a in visible_opponents if a.scaredTimer > 0]
    if len(scared_ghosts) > 0:
        scared_dists = [self.getMazeDistance(myPos, a.getPosition()) for a in scared_ghosts]
        min_scared_dist = min(scared_dists)
        if min_scared_dist > 0: features['scaredGhostProximity'] = 1.0 / min_scared_dist
        
    capsules = self.getCapsules(successor)
    if len(capsules) > 0 and capsule_active:
        minDistance = min([self.getMazeDistance(myPos, c) for c in capsules])
        if minDistance > 0: features['distanceToCapsule'] = 1.0 / minDistance
            
    for feature in features:
        features[feature] = max(0.0, min(1.0, features[feature]))

    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)

    myState = state.getAgentState(self.index)
    nextMyState = nextState.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    myPos = state.getAgentPosition(self.index)
    successor_pos = successor.getAgentPosition(self.index)

    # --- Offensive Safety/Dense Rewards ---
    threatening_ghost_indices = [g for g in self.getOpponents(state) 
        if not state.getAgentState(g).isPacman and 
           state.getAgentPosition(g) is not None and 
           self.getMazeDistance(myPos, state.getAgentPosition(g)) <= 5]
    is_threatened = len(threatening_ghost_indices) > 0
    
    if myState.numCarrying >= 2 or (myState.numCarrying >= 1 and is_threatened):
        current_dist = self.getMazeDistance(myPos, self.start)
        next_dist = self.getMazeDistance(successor_pos, self.start)
        if next_dist < current_dist: reward += 0.2 # Dense reward for returning home
        
    if myState.numCarrying == 0:
        foodList = self.getFood(state).asList()
        if foodList:
            current_min_dist = min([self.getMazeDistance(myPos, food) for food in foodList])
            next_min_dist = min([self.getMazeDistance(successor_pos, food) for food in foodList])
            if next_min_dist < current_min_dist: reward += 0.1 # Dense reward for chasing food

    if is_threatened and myState.isPacman:
        closest_ghost_idx = min(threatening_ghost_indices, key=lambda g: self.getMazeDistance(myPos, state.getAgentPosition(g)))
        closest_ghost_pos = state.getAgentPosition(closest_ghost_idx)
        if closest_ghost_pos:
            current_ghost_dist = self.getMazeDistance(myPos, closest_ghost_pos)
            next_ghost_dist = self.getMazeDistance(successor_pos, closest_ghost_pos)
            if next_ghost_dist > current_ghost_dist: reward += 0.5 # Flee reward

    # --- Sparse Achievement Rewards ---
    if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
        reward += 0.5 # Reduced eat food reward (sparse positive)
        
    if len(self.getCapsules(nextState)) < len(self.getCapsules(state)):
        reward += 0.4 # Reduced capsule reward

    if myState.isPacman and not nextMyState.isPacman:
        if myState.numCarrying > 0:
            reward += myState.numCarrying * 0.5 
            
    # CRITICAL FIX: Reduced death penalty to half the max penalty
    if myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start:
        reward -= 0.5 

    return max(-1.0, min(1.0, reward)) 

class DefensiveAgent(ApproximateQAgent):
  """
  Agent 2: Defensive Sentinel, focuses on intercepting invaders, using a Particle Filter.
  """
  
  def registerInitialState(self, gameState):
      ApproximateQAgent.registerInitialState(self, gameState)
      # Particle Filter initialization code...
      walls = gameState.getWalls()
      width = gameState.data.layout.width
      height = gameState.data.layout.height
      center_x = width // 2
      if self.isRed: 
          opponent_start_x = center_x
          opponent_end_x = width 
      else:
          opponent_start_x = 0
          opponent_end_x = center_x + 1 
      self.legalPositions = []
      for x in range(opponent_start_x, opponent_end_x):
          for y in range(1, height - 1):
              if not walls[x][y]:
                  self.legalPositions.append((x, y))
      self.beliefs = {}
      for oppIndex in self.getOpponents(gameState):
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      self.lastNoisyDistances = None

  def initialize_uniform_belief(self):
      belief = util.Counter()
      if not self.legalPositions: return belief 
      prob = 1.0 / len(self.legalPositions)
      for p in self.legalPositions: belief[p] = prob
      return belief
      
  # Placeholder for actual Particle Filter logic (Elapse and Observe)
  def elapse_time(self, oppIndex, gameState): 
      # Simplified elapse time logic for clean paste
      newBelief = util.Counter()
      currentBelief = self.beliefs[oppIndex]
      walls = gameState.getWalls()

      for pos, prob in currentBelief.items():
          if prob > 0:
              possible_successors = []
              for action in [game.Directions.NORTH, game.Directions.EAST, game.Directions.SOUTH, game.Directions.WEST, game.Directions.STOP]:
                  dx, dy = game.Actions.directionToVector(action)
                  next_x, next_y = int(pos[0] + dx), int(pos[1] + dy)
                  nextPos = (next_x, next_y)
                  
                  if nextPos == pos and not walls[pos[0]][pos[1]]:
                      possible_successors.append(nextPos)
                  elif nextPos != pos and nextPos in self.legalPositions:
                      possible_successors.append(nextPos)
              
              unique_successors = list(set(possible_successors))
              if not unique_successors: unique_successors = [pos] # Stay if nowhere to go
              
              transition_prob = 1.0 / len(unique_successors)
              for nextPos in unique_successors:
                  newBelief[nextPos] += prob * transition_prob
                  
      if newBelief.totalCount() > 0:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
      else:
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      
  def observe(self, oppIndex, gameState): 
      # Simplified observe logic for clean paste
      if gameState.getAgentPosition(oppIndex) is not None: return
          
      noisyDistance = gameState.getAgentDistances()[oppIndex]
      currentBelief = self.beliefs[oppIndex]
      newBelief = util.Counter()
      myPos = gameState.getAgentPosition(self.index)
      
      if myPos is None: return
          
      for pos, prob in currentBelief.items():
          if prob > 0:
              trueDistance = self.getMazeDistance(myPos, pos)
              likelihood = gameState.getDistanceProb(trueDistance, noisyDistance)
              newBelief[pos] = prob * likelihood
              
      if newBelief.totalCount() == 0:
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      else:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
          
  def get_estimated_position(self, oppIndex):
      belief = self.beliefs[oppIndex]
      if not belief: return None
      max_prob = -1.0
      best_pos = None
      for pos, prob in belief.items():
          if prob > max_prob: max_prob = prob; best_pos = pos
      if max_prob > 0.001: return best_pos
      return None
      
  def chooseAction(self, gameState):
      # 1. Update Particle Filter beliefs
      for oppIndex in self.getOpponents(gameState):
          oppState = gameState.getAgentState(oppIndex)
          if oppState.isPacman or gameState.getAgentPosition(oppIndex) is None: 
              self.elapse_time(oppIndex, gameState)
              self.observe(oppIndex, gameState)
          else:
              self.beliefs[oppIndex] = self.initialize_uniform_belief()
      # 2. Proceed with Q-Learning update and action selection
      return ApproximateQAgent.chooseAction(self, gameState)


  def getFeatures(self, state, action):
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    
    # === General/Coordination Features ===
    features['bias'] = ApproximateQAgent.getFeatures(self, state, action)['bias']
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_index = self.getTeammateIndex()
    teammate_state = successor.getAgentState(teammate_index)
    teammate_pos = teammate_state.getPosition()
    if teammate_pos is not None:
        teammate_dist = self.getMazeDistance(myPos, teammate_pos)
        if teammate_dist > 0: features['teammateDistance'] = 1.0 / teammate_dist 
        features['teammateIsPacman'] = 1.0 if teammate_state.isPacman else 0.0

    # 1. Opponent/Invader Features
    enemies = [successor.getAgentState(i) for i in self.getOpponents(successor)]
    invaders = [a for a in enemies if a.isPacman and a.getPosition() != None]
    features['numInvaders'] = float(len(invaders)) 
    
    if len(invaders) > 0:
      dists = [self.getMazeDistance(myPos, a.getPosition()) for a in invaders]
      min_dist = min(dists)
      if min_dist > 0: features['invaderProximity_chase'] = 1.0 / min_dist
    
    estimated_targets = []
    if len(invaders) == 0:
        for oppIndex in self.getOpponents(state):
            if state.getAgentPosition(oppIndex) is None: 
                est_pos = self.get_estimated_position(oppIndex)
                if est_pos is not None: estimated_targets.append(est_pos)

        if len(estimated_targets) > 0:
            min_est_dist = min([self.getMazeDistance(myPos, p) for p in estimated_targets])
            if min_est_dist > 0: features['invaderProximity_filter'] = 1.0 / min_est_dist

    # 2. Status Features
    features['isGhost'] = 1.0 if not myState.isPacman else 0.0 
    features['isScared'] = 1.0 if myState.scaredTimer > 0 else 0.0 
            
    # 3. Patrolling (Refined)
    width = state.data.layout.width
    center_x = width // 2
    patrol_x = center_x - 1 if self.isRed else center_x + 1
    patrol_points = []
    for y in [1, 2, 6, 7, 8, 9, 13, 14]:
        if not state.hasWall(patrol_x, y): patrol_points.append((patrol_x, y))

    if len(invaders) == 0 and features.get('invaderProximity_filter', 0) == 0 and len(patrol_points) > 0:
        min_patrol_dist = min([self.getMazeDistance(myPos, p) for p in patrol_points])
        if min_patrol_dist > 0: features['distanceToPatrolPoint'] = 1.0 / min_patrol_dist
        
    for feature in features:
        features[feature] = max(0.0, min(1.0, features[feature]))

    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)
    
    myState = state.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    
    # --- Patrol Dense Reward ---
    width = state.data.layout.width
    center_x = width // 2
    patrol_x = center_x - 1 if self.isRed else center_x + 1
    patrol_points_list = []
    for y in [1, 2, 6, 7, 8, 9, 13, 14]:
        if not state.hasWall(patrol_x, y): patrol_points_list.append((patrol_x, y))
             
    if (len(patrol_points_list) > 0 and 
        len([a for a in self.getOpponents(state) if state.getAgentState(a).isPacman]) == 0):
        
        current_min_dist = min([self.getMazeDistance(myState.getPosition(), p) for p in patrol_points_list])
        next_min_dist = min([self.getMazeDistance(successor.getAgentPosition(self.index), p) for p in patrol_points_list])
        
        # CRITICAL FIX 2: Increased dense patrol reward to 0.5
        if next_min_dist < current_min_dist: reward += 0.5 
        
    # === Coordination/Chasing Rewards ===
    teammate_index = self.getTeammateIndex()
    teammate_state = state.getAgentState(teammate_index)
    # CRITICAL FIX 2: Increased teammate protection reward
    if not myState.isPacman and teammate_state.isPacman: reward += 0.05 

    # 1. Goal Achievement Rewards (Positive)
    for i in self.getOpponents(state):
        enemy = state.getAgentState(i)
        nextEnemy = nextState.getAgentState(i)
        if enemy.isPacman and not nextEnemy.isPacman: 
            # CRITICAL FIX 3: Max positive sparse reward for capture
            reward += 1.0 
    
    myPos = state.getAgentState(self.index).getPosition()
    invaders = [state.getAgentPosition(i) for i in self.getOpponents(state) if state.getAgentState(i).isPacman and state.getAgentPosition(i) is not None]
    
    if len(invaders) > 0:
        old_min_dist = min([self.getMazeDistance(myPos, p) for p in invaders])
        new_min_dist = min([self.getMazeDistance(successor.getAgentPosition(self.index), p) for p in invaders])
        if new_min_dist < old_min_dist: reward += 0.4 # Dense chase reward

    # 2. Penalty Rewards (Negative)
    food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    if food_defended_lost > 0: reward -= 1.0 # Max penalty for losing food

    return max(-1.0, min(1.0, reward))