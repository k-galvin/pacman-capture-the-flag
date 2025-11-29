# KATE GALVIN

from captureAgents import CaptureAgent
import random, time, util
import game
import json
from collections import defaultdict
import os 
import math

##################
# Game Constants #
##################

TRAINING = False # <--- MUST BE TRUE for training
# CRITICAL: MODERATE, BALANCED SETTINGS FOR STABILITY
ALPHA = 0.05
DISCOUNT = 0.98
# --- REVISED EXPLORATION & DECAY FOR SINGLE-RUN TRAINING (1100 GAMES) ---
EPSILON_START = 0.7 
EPSILON_END = 0.01
# Calculated as (0.01 / 0.7)^(1/1100) = 0.99616
EPSILON_DECAY = 0.99616 
# --------------------------------------------------------------------------

START_PUSH_EPISODES = 20
CARRY_LIMIT = 5
NUM_PARTICLES = 100 
EXPLORATION_THRESHOLD = 5
EXPLORATION_BONUS = 0.005 # Small bonus since rewards are normalized
SPARSE_REWARD_ATTENUATION = 0.0 

# Custom Constants
MAX_MAZE_DIST = 40.0 # Used for distance normalization
WEIGHT_PATH = 'weights_KATE.json' 
# --- FEATURE AND REWARD CONSTANTS ---
FEATURE_BOOST = 5.0 # NEW: Boosts offensive feature magnitude to accelerate learning
REWARD_DEPOSIT_FOOD = 1.0
REWARD_DEATH_PENALTY = -1.0
REWARD_CAPTURE_OPPONENT = 1.0
REWARD_FOOD_LOSS_PENALTY = -1.0
REWARD_EAT_FOOD = 0.1
REWARD_EAT_CAPSULE = 0.2
REWARD_MOVEMENT_BOOST = 0.15 # Dense reward for moving toward a goal
# ---------------------------------------------------------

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
  A Q-Learning agent that uses a single policy (Standard Approximate Q-Learning).
  """
  def __init__(self, index):
    CaptureAgent.__init__(self, index)
    
    self.weights = util.Counter() 
    
    # These are initialized to global constants but will be dynamically updated
    self.alpha = ALPHA
    self.discount = DISCOUNT
    self.epsilon = EPSILON_START
    self.lastState = None
    self.lastAction = None
    self.lastChosenAction = None
    self.episodesSoFar = 0
    self.action_counts = util.Counter()
    self.EXPLORATION_THRESHOLD = EXPLORATION_THRESHOLD
    self.EXPLORATION_BONUS = EXPLORATION_BONUS
    self.isRed = None 
    self.dist_cache = {} 


  def registerInitialState(self, gameState):
    self.start = gameState.getAgentPosition(self.index)
    CaptureAgent.registerInitialState(self, gameState)
    self.totalFood = len(self.getFood(gameState).asList()) + len(self.getFoodYouAreDefending(gameState).asList())
    self.numOpponents = len(self.getOpponents(gameState))
    
    self.isRed = gameState.isOnRedTeam(self.index)
    
    self.width = gameState.data.layout.width
    self.height = gameState.data.layout.height
    self.center_x = self.width // 2
    
    self.loadWeights()
    
  def getTeammateIndex(self):
      team_indices = self.getTeam(self.getCurrentObservation())
      if not team_indices:
          current_state = self.getCurrentObservation()
          if current_state:
              team_indices = self.getTeam(current_state)
          else:
              return [i for i in range(4) if i != self.index and i % 2 == self.index % 2][0]

      return [i for i in team_indices if i != self.index][0]


  def loadWeights(self):
    """ Loads a single set of weights. """
    try:
      with open(WEIGHT_PATH, 'r') as f:
        weights_data = json.load(f)
        self.weights = util.Counter(weights_data.get('weights', {}))
        
        if TRAINING:
          print(f"Weights loaded from {WEIGHT_PATH}")
          
    except (IOError, json.JSONDecodeError):
      if TRAINING:
        print("No weights file found. Starting with empty weights.")


  def saveWeights(self):
    """ Saves the single set of weights. """
    weights_data = {
      'weights': dict(self.weights)
    }
    try:
        with open(WEIGHT_PATH, 'w') as f:
          json.dump(weights_data, f)
        
        if TRAINING:
            print(f"Weights saved successfully to {WEIGHT_PATH}")
            
    except IOError as e:
        if TRAINING:
            print(f"ERROR: Could not save weights to {WEIGHT_PATH}. Check directory permissions. Details: {e}")
        pass


  def getExplorationBonus(self, state, action):
    """ Adds a small bonus to Q-values for underexplored state-action pairs. """
    if not TRAINING:
        return 0.0

    pos = state.getAgentPosition(self.index)
    state_action_key = (pos, action) 
    
    if self.action_counts[state_action_key] < self.EXPLORATION_THRESHOLD:
        return self.EXPLORATION_BONUS
    return 0.0

  def getQValue(self, state, action):
    """
    Compute the Q-value for a state-action pair using the single weight vector.
    """
    features = self.getFeatures(state, action)
    
    q_value = features * self.weights
    
    if TRAINING:
        q_value += self.getExplorationBonus(state, action)
    
    return q_value

  def computeValueFromQValues(self, state):
    legalActions = state.getLegalActions(self.index)
    if not legalActions:
      return 0.0
    # Returns the MAX Q-value from the *feature vector* calculation (no epsilon bonus here)
    return max([self.getFeatures(state, action) * self.weights for action in legalActions])

  def computeActionFromQValues(self, state):
    legalActions = state.getLegalActions(self.index)
    if not legalActions:
      return None

    best_actions = []
    max_q = -float('inf')

    for action in legalActions:
      q_val = self.getQValue(state, action) # Includes Exploration Bonus in TRAINING
      if q_val > max_q:
        max_q = q_val
        best_actions = [action]
      elif q_val == max_q:
        best_actions.append(action)

    if not best_actions:
        return random.choice(legalActions)
        
    return random.choice(best_actions) 

  def chooseAction(self, gameState):
    myPos = gameState.getAgentPosition(self.index)
    
    # --- DYNAMIC ALPHA ADJUSTMENT (CRITICAL FOR TRAINING) ---
    # This replaces manual phase adjustment for single-run training
    if TRAINING:
        if self.episodesSoFar <= 300:
            self.alpha = 0.05
        elif self.episodesSoFar <= 700:
            self.alpha = 0.03
        else: # 701 onwards
            self.alpha = 0.01

    # --- 1. Update Distance Cache ---
    if myPos:
        self.dist_cache['myPos'] = myPos
        self.dist_cache['start_dist'] = self.getMazeDistance(myPos, self.start)
        
        teammate_pos = gameState.getAgentPosition(self.getTeammateIndex())
        self.dist_cache['teammate_dist'] = self.getMazeDistance(myPos, teammate_pos) if teammate_pos else float('inf')
        
        self.cacheSpecificDistances(gameState, myPos)

    # --- 2. Q-Learning Update/Action Selection ---
    if self.lastState is not None and TRAINING:
        reward = self.getReward(self.lastState, self.lastAction, gameState)
        self.update(self.lastState, self.lastAction, gameState, reward)

    legalActions = gameState.getLegalActions(self.index)
    action = None
    if legalActions:
      if util.flipCoin(self.epsilon) and TRAINING:
        action = random.choice(legalActions)
      else:
        action = self.computeActionFromQValues(gameState)

    if TRAINING and action is not None:
        pos = gameState.getAgentPosition(self.index)
        self.action_counts[(pos, action)] += 1
        
    self.lastState = gameState
    self.lastAction = action
    self.lastChosenAction = action

    if TRAINING:
        # Decays epsilon toward EPSILON_END using the calculated single-run decay rate
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    return action
    
  def cacheSpecificDistances(self, gameState, myPos):
      """To be implemented by child classes for role-specific caching."""
      pass

  def getFeatures(self, state, action):
    features = util.Counter()
    features['bias'] = 1.0 
    return features

  def getSuccessor(self, gameState, action):
    """ Simple successor calculation without double-call. """
    return gameState.generateSuccessor(self.index, action)

  def getReward(self, state, action, nextState):
      reward = 0.0

      if action == game.Directions.STOP:
          reward -= 0.02 
      
      # Punish reverse moves slightly (Confirmed by Reflex agent analysis)
      if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]:
          reward -= 0.01

      if TRAINING and self.episodesSoFar < START_PUSH_EPISODES:
          myState = state.getAgentState(self.index)
          nextMyState = nextState.getAgentState(self.index)
          
          myPos = myState.getPosition()
          nextMyPos = nextMyState.getPosition()

          if myPos and nextMyPos:
              current_dist_to_start = self.getMazeDistance(myPos, self.start)
              next_dist_to_start = self.getMazeDistance(nextMyPos, self.start)

              if next_dist_to_start > current_dist_to_start:
                  reward += 0.02 
              elif next_dist_to_start < current_dist_to_start and current_dist_to_start < 5:
                  reward -= 0.02 
      
      return reward

  def update(self, state, action, nextState, reward):
    """
    Standard Q-Learning update rule applied to the single weights vector.
    """
    features = self.getFeatures(state, action)
    
    # We use the raw Q-value (features * weights), not the Q-value with exploration bonus
    old_value = features * self.weights
    future_value = self.computeValueFromQValues(nextState)
    
    # Calculate difference using the dynamically set alpha
    difference = (reward + self.discount * future_value) - old_value

    is_defensive_agent = isinstance(self, DefensiveAgent)
    is_offensive_agent = isinstance(self, OffensiveAgent)
    food_defended_lost = 0

    if is_defensive_agent:
        food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    
    # Standard Q-Learning Update with masking
    for feature, value in features.items():
        # --- ATTRIBUTION / MASKING LOGIC ---
        
        # 1. Defensive Agent Masking (Targeted Fix for Food Loss)
        if is_defensive_agent and difference < 0 and food_defended_lost > 0:
            # If the penalty is food loss, mask features that are meant to be positive
            if feature in ['distanceToPatrolPoint_scaled', 'teammateDistance_norm', 'isGhost']:
                 continue
        
        # 2. Offensive Agent Masking (Targeted Fix for Death Penalty)
        myState = state.getAgentState(self.index)
        nextMyState = nextState.getAgentState(self.index)
        died = myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start
        
        if is_offensive_agent and died and difference < 0:
            # If the penalty is death, mask features that relate to attack/food/capsules
            if feature in ['distanceToClosestFood_norm', 'eatsFood', 'distanceToCapsule_norm', 'numCarrying', 'isLoadedInvader']:
                continue
            
        self.weights[feature] += self.alpha * difference * value
        
        # Enforce [-1, 1] constraint (CRITICAL for stability)
        self.weights[feature] = max(-1.0, min(1.0, self.weights[feature]))

  def final(self, state):
    "Called at the end of each game."
    self.episodesSoFar += 1
    if TRAINING:
        self.saveWeights()
    CaptureAgent.final(self, state)

class OffensiveAgent(ApproximateQAgent):
  
  def cacheSpecificDistances(self, gameState, myPos):
      foodList = self.getFood(gameState).asList()
      capsules = self.getCapsules(gameState)
      
      self.dist_cache['food_dists'] = {food: self.getMazeDistance(myPos, food) for food in foodList}
      self.dist_cache['capsule_dists'] = {cap: self.getMazeDistance(myPos, cap) for cap in capsules}
      
      visible_opponents = [gameState.getAgentState(o) for o in self.getOpponents(gameState) if gameState.getAgentState(o).getPosition() is not None]
      self.dist_cache['ghost_dists'] = {a.getPosition(): self.getMazeDistance(myPos, a.getPosition()) for a in visible_opponents if not a.isPacman}

  def getFeatures(self, state, action):
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition() 
    
    if myPos is None: return features 

    features['bias'] = ApproximateQAgent.getFeatures(self, state, action)['bias']
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    # Teammate Proximity (Normalized, encourages distance if offensive)
    teammate_dist = self.dist_cache.get('teammate_dist', MAX_MAZE_DIST)
    # NEW: Inversion (multiplying by -1) encourages separation when the learned weight is positive.
    features['teammateDistance_norm'] = -((MAX_MAZE_DIST - teammate_dist) / MAX_MAZE_DIST)
    features['teammateCarryingFood'] = 1.0 if teammate_state.numCarrying > 0 else 0.0
    features['teammateOnDefense'] = 1.0 if not teammate_state.isPacman else 0.0

    threatening_ghosts = [pos for pos, dist in self.dist_cache['ghost_dists'].items() 
        if state.getAgentState(self.getOpponents(state)[0]).scaredTimer == 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer == 0] 
    is_threatened = len(threatening_ghosts) > 0
    
    if is_threatened:
        min_ghost_dist = min([self.getMazeDistance(myPos, pos) for pos in threatening_ghosts])
        if min_ghost_dist <= 5: 
            # Normalized: 0 (safe) to 1 (closest possible threat). FEATURE_BOOST applied.
            features['ghostProximity_threat'] = (1.0 - (min_ghost_dist / 5.0)) * FEATURE_BOOST 
            
    food_active = not (is_threatened and myState.isPacman)
    capsule_active = food_active 

    # --- OFFENSIVE LOGIC ---
    
    # 3. Food Collection (Normalized Distance Feature)
    if food_active and self.dist_cache['food_dists']:
        foodList = self.getFood(state).asList()
        if foodList:
            # Min distance to food after taking action
            minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
            # Normalized: 0 (far) to 1 (near). FEATURE_BOOST applied.
            features['distanceToClosestFood_norm'] = ((MAX_MAZE_DIST - minDistance) / MAX_MAZE_DIST) * FEATURE_BOOST 
    
    # Food Eaten is a binary feature indicating an immediate reward
    if len(self.getFood(state).asList()) > len(self.getFood(successor).asList()) and food_active: features['eatsFood'] = 1.0
        
    # 4. Return Home Logic (Normalized Distance Feature)
    features['numCarrying'] = float(myState.numCarrying) / CARRY_LIMIT
    features['isLoadedInvader'] = 1.0 if myState.isPacman and myState.numCarrying > 0 else 0.0

    should_return = myState.numCarrying >= 1 # Prioritize return after 1 pellet
    if should_return:
        dist_to_start = self.getMazeDistance(myPos, self.start)
        # Normalized: 0 (far) to 1 (home). FEATURE_BOOST applied.
        features['distanceToStart_carrying_norm'] = ((MAX_MAZE_DIST - dist_to_start) / MAX_MAZE_DIST) * FEATURE_BOOST
        
    # 5. Scared Ghost & Capsule Logic
    scared_ghosts = [pos for pos, dist in self.dist_cache['ghost_dists'].items() 
        if state.getAgentState(self.getOpponents(state)[0]).scaredTimer > 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer > 0]
    if len(scared_ghosts) > 0:
        min_scared_dist = min([self.getMazeDistance(myPos, pos) for pos in scared_ghosts])
        # Normalized: 0 (far) to 1 (near). FEATURE_BOOST applied.
        features['scaredGhostProximity_norm'] = ((MAX_MAZE_DIST - min_scared_dist) / MAX_MAZE_DIST) * FEATURE_BOOST
        
    if capsule_active and self.dist_cache['capsule_dists']:
        minDistance = min([self.getMazeDistance(myPos, c) for c in self.dist_cache['capsule_dists'].keys()])
        # Normalized: 0 (far) to 1 (near). FEATURE_BOOST applied.
        features['distanceToCapsule_norm'] = ((MAX_MAZE_DIST - minDistance) / MAX_MAZE_DIST) * FEATURE_BOOST
        
    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)

    myState = state.getAgentState(self.index)
    nextMyState = nextState.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    myPos = state.getAgentPosition(self.index)
    successor_pos = successor.getAgentPosition(self.index)
    
    if myPos is None or successor_pos is None: return max(REWARD_DEATH_PENALTY, min(REWARD_DEPOSIT_FOOD, reward))

    threatening_ghost_indices = [g for g in self.getOpponents(state) 
        if not state.getAgentState(g).isPacman and 
           state.getAgentPosition(g) is not None and 
           self.getMazeDistance(myPos, state.getAgentPosition(g)) <= 5]
    is_threatened = len(threatening_ghost_indices) > 0
    
    # 1. Return Home Incentive (Normalized Dense Reward)
    if myState.numCarrying >= 1:
        current_dist = self.getMazeDistance(myPos, self.start)
        next_dist = self.getMazeDistance(successor_pos, self.start)
        if next_dist < current_dist: reward += REWARD_MOVEMENT_BOOST 
        
    # 2. Food Chasing Incentive (Normalized Dense Reward)
    if myState.numCarrying == 0:
        foodList = self.getFood(state).asList()
        if foodList:
            current_min_dist = min([self.getMazeDistance(myPos, food) for food in foodList])
            next_min_dist = min([self.getMazeDistance(successor_pos, food) for food in foodList])
            reward_boost = REWARD_MOVEMENT_BOOST if next_min_dist < current_min_dist else 0.0 
            reward += reward_boost
            
    # 3. Fleeing Threat (Normalized Dense Reward) - Aligned with Survival Priority
    if is_threatened and myState.isPacman:
        closest_ghost_idx = min(threatening_ghost_indices, key=lambda g: self.getMazeDistance(myPos, state.getAgentPosition(g)))
        closest_ghost_pos = state.getAgentPosition(closest_ghost_idx)
        if closest_ghost_pos:
            current_ghost_dist = self.getMazeDistance(myPos, closest_ghost_pos)
            next_ghost_dist = self.getMazeDistance(successor_pos, closest_ghost_pos)
            if next_ghost_dist > current_ghost_dist: reward += REWARD_MOVEMENT_BOOST 

    # --- Sparse Achievement Rewards (Normalized) ---
    if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
        reward += REWARD_EAT_FOOD 
        
    if len(self.getCapsules(nextState)) < len(self.getCapsules(state)):
        reward += REWARD_EAT_CAPSULE 

    # 4. Deposit Food Reward (CRITICAL: Normalized Flat Bonus)
    if myState.isPacman and not nextMyState.isPacman:
        if myState.numCarrying > 0:
            reward += REWARD_DEPOSIT_FOOD # Base deposit reward (MAXIMUM)
            reward += myState.numCarrying * 0.1 # Small bonus per pellet
            
    # 5. Death Penalty (MAXIMUM PENALTY)
    if myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start:
        reward += REWARD_DEATH_PENALTY 

    return max(REWARD_DEATH_PENALTY, min(REWARD_DEPOSIT_FOOD, reward)) # Ensure reward stays between [-1, 1]

class DefensiveAgent(ApproximateQAgent):
  
  def registerInitialState(self, gameState):
      ApproximateQAgent.registerInitialState(self, gameState)
      walls = gameState.getWalls()
      
      if self.isRed: 
          opponent_start_x = self.center_x + 1
          opponent_end_x = self.width 
      else:
          opponent_start_x = 0
          opponent_end_x = self.center_x 

      self.legalPositions = []
      for x in range(opponent_start_x, opponent_end_x):
          for y in range(1, self.height - 1):
              if not walls[x][y]:
                  self.legalPositions.append((x, y))
              
      self.beliefs = {}
      for oppIndex in self.getOpponents(gameState):
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      self.lastNoisyDistances = None

      self.defensive_food_pos = self.getFoodYouAreDefending(gameState).asList()
      
      # Patrol points near the center line
      self.patrol_points = []
      patrol_x = self.center_x - 1 if self.isRed else self.center_x + 1
      for y in [6, 7, 8, 9]:
          if not gameState.hasWall(patrol_x, y): self.patrol_points.append((patrol_x, y))


  def initialize_uniform_belief(self):
      belief = util.Counter()
      if not self.legalPositions: return belief 
      prob = 1.0 / len(self.legalPositions)
      for p in self.legalPositions: belief[p] = prob
      return belief
      
  def elapse_time(self, oppIndex, gameState): 
      # Simplistic transition model (assuming uniform random moves by opponent)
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
                  
                  is_crossing_back_red = self.isRed and next_x <= self.center_x - 1
                  is_crossing_back_blue = not self.isRed and next_x >= self.center_x
                  
                  if is_crossing_back_red or is_crossing_back_blue:
                      continue
                      
                  if nextPos == pos and not walls[pos[0]][pos[1]]:
                      possible_successors.append(nextPos)
                  elif nextPos != pos and nextPos in self.legalPositions:
                      possible_successors.append(nextPos)
              
              unique_successors = list(set(possible_successors))
              if not unique_successors: unique_successors = [pos] 
              
              transition_prob = 1.0 / len(unique_successors)
              for nextPos in unique_successors:
                  newBelief[nextPos] += prob * transition_prob
                      
      if newBelief.totalCount() > 0:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
      else:
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      
  def observe(self, oppIndex, gameState): 
      if gameState.getAgentPosition(oppIndex) is not None: 
          pos = gameState.getAgentPosition(oppIndex)
          newBelief = util.Counter()
          newBelief[pos] = 1.0
          self.beliefs[oppIndex] = newBelief
          return
          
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
      
      # Use the position with maximum probability (mode) as the best estimate
      max_prob = -1.0
      best_pos = None
      for pos, prob in belief.items():
          if prob > max_prob: max_prob = prob; best_pos = pos
      
      # Only return an estimate if the belief is relatively concentrated
      if max_prob > 0.005: return best_pos 
      return None
      
  def chooseAction(self, gameState):
      for oppIndex in self.getOpponents(gameState):
          oppState = gameState.getAgentState(oppIndex)
          
          if oppState.isPacman:
              # Opponent is an invader, track/filter
              self.elapse_time(oppIndex, gameState)
              self.observe(oppIndex, gameState)
          elif gameState.getAgentPosition(oppIndex) is not None:
              # Opponent is a visible ghost, set belief to known position (done in observe)
              self.observe(oppIndex, gameState)
          else:
              # Opponent is an invisible ghost, reset belief to uniform (simplification)
              self.beliefs[oppIndex] = self.initialize_uniform_belief()
              
      return ApproximateQAgent.chooseAction(self, gameState)

  def cacheSpecificDistances(self, gameState, myPos):
      
      enemies = [gameState.getAgentState(i) for i in self.getOpponents(gameState)]
      invaders = [a.getPosition() for a in enemies if a.isPacman and a.getPosition() != None]
      self.dist_cache['invader_dists'] = {pos: self.getMazeDistance(myPos, pos) for pos in invaders}
      
      estimated_targets = []
      if len(invaders) == 0:
          for oppIndex in self.getOpponents(gameState):
              est_pos = self.get_estimated_position(oppIndex)
              
              if est_pos is not None:
                  is_on_my_side = (self.isRed and est_pos[0] < self.center_x) or (not self.isRed and est_pos[0] > self.center_x - 1)
                  if is_on_my_side:
                      estimated_targets.append(est_pos)

      self.dist_cache['filter_dists'] = {pos: self.getMazeDistance(myPos, pos) for pos in estimated_targets}

      self.dist_cache['patrol_dists'] = {p: self.getMazeDistance(myPos, p) for p in self.patrol_points}
      
      if self.defensive_food_pos:
          self.dist_cache['min_defensive_food_dist'] = min([self.getMazeDistance(myPos, food) for food in self.defensive_food_pos])
      else:
          self.dist_cache['min_defensive_food_dist'] = float('inf')


  def getFeatures(self, state, action):
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    
    if myPos is None: return features 

    features['bias'] = ApproximateQAgent.getFeatures(self, state, action)['bias']
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    # Teammate Distance (Normalized)
    teammate_dist = self.dist_cache.get('teammate_dist', MAX_MAZE_DIST)
    features['teammateDistance_norm'] = (MAX_MAZE_DIST - teammate_dist) / MAX_MAZE_DIST 
    features['teammateIsPacman'] = 1.0 if teammate_state.isPacman else 0.0

    # 1. Opponent/Invader Features
    invaders = self.dist_cache['invader_dists']
    features['numInvaders'] = float(len(invaders)) 
    
    if len(invaders) > 0:
      min_dist = min([self.getMazeDistance(myPos, pos) for pos in invaders.keys()])
      if min_dist > 0: 
          # Normalized: 0 (far) to 1 (near) - chase motive (weight must be positive)
          features['chase_scaled'] = (MAX_MAZE_DIST - min_dist) / MAX_MAZE_DIST
          # Linear proximity feature (0-1 range, 1 is min_dist=1)
          features['invaderProximity_chase'] = 1.0 - (min_dist / MAX_MAZE_DIST)
    
    # 2. Inferred Target Features (CRITICAL: Aligned with Reflex generalEnemyDistance)
    estimated_targets = self.dist_cache['filter_dists']
    if len(invaders) == 0 and len(estimated_targets) > 0:
        min_est_dist = min([self.getMazeDistance(myPos, pos) for pos in estimated_targets.keys()])
        
        if min_est_dist > 0: 
            # Normalized: 0 (far) to 1 (near) - chase motive (weight must be positive)
            features['filter_scaled'] = (MAX_MAZE_DIST - min_est_dist) / MAX_MAZE_DIST
            # Linear proximity feature (0-1 range)
            features['invaderProximity_filter'] = 1.0 - (min_est_dist / MAX_MAZE_DIST) 
            
    # 3. Status Features
    features['isGhost'] = 1.0 if not myState.isPacman else 0.0 
    features['isScared'] = 1.0 if myState.scaredTimer > 0 else 0.0 
    
    # 4. Defensive Food Proximity (Normalized, 0-1 range)
    if self.defensive_food_pos:
        min_food_dist = min(self.defensive_food_pos, key=lambda p: self.getMazeDistance(myPos, p))
        dist_to_food = self.getMazeDistance(myPos, min_food_dist)
        # Normalized: 0 (far) to 1 (near)
        features['distanceToDefensiveFood_norm'] = (MAX_MAZE_DIST - dist_to_food) / MAX_MAZE_DIST 
        
    # 5. Patrolling (Max-Distance Scaled)
    if len(invaders) == 0 and len(estimated_targets) == 0 and self.patrol_points:
        successor_pos = successor.getAgentPosition(self.index)
        if successor_pos in self.patrol_points:
            features['atPatrolBottleneck'] = 1.0 
        else:
            min_patrol_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
            # Normalized: 0 (far) to 1 (near) - C - dist trick (weight must be positive)
            features['distanceToPatrolPoint_scaled'] = (MAX_MAZE_DIST - min_patrol_dist) / MAX_MAZE_DIST
        
    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)
    
    myState = state.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    
    # --- Patrol Dense Reward (Low priority) ---
    if (self.patrol_points and len([a for a in self.getOpponents(state) if state.getAgentState(a).isPacman]) == 0):
        
        myPos = myState.getPosition()
        successor_pos = successor.getAgentPosition(self.index)
        
        if myPos and successor_pos:
            current_min_dist = min([self.getMazeDistance(myPos, p) for p in self.patrol_points])
            next_min_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
            
            if next_min_dist < current_min_dist: reward += 0.05 
            elif successor_pos in self.patrol_points and successor_pos != myPos: reward += 0.1 
            
    # === Coordination/Chasing Rewards ===
    teammate_state = state.getAgentState(self.getTeammateIndex())
    if not myState.isPacman and teammate_state.isPacman: reward += 0.05 

    # 1. Capture Reward (CRITICAL: MAX REWARD)
    for i in self.getOpponents(state):
        enemy = state.getAgentState(i)
        nextEnemy = nextState.getAgentState(i)
        if enemy.isPacman and not nextEnemy.isPacman: 
            reward += REWARD_CAPTURE_OPPONENT 
    
    myPos = state.getAgentState(self.index).getPosition()
    invaders = [state.getAgentPosition(i) for i in self.getOpponents(state) if state.getAgentState(i).isPacman and state.getAgentPosition(i) is not None]
    
    # 2. Dense chase reward (CRITICAL: Normalized)
    if len(invaders) > 0 and myPos:
        old_min_dist = min([self.getMazeDistance(myPos, p) for p in invaders])
        new_min_dist = min([self.getMazeDistance(successor.getAgentPosition(self.index), p) for p in invaders])
        reward_boost = REWARD_MOVEMENT_BOOST if new_min_dist < old_min_dist else 0.0 
        reward += reward_boost

    # 3. Penalty Rewards (Food Loss: MAX PENALTY)
    food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    if food_defended_lost > 0: 
        reward += REWARD_FOOD_LOSS_PENALTY 

    return max(REWARD_FOOD_LOSS_PENALTY, min(REWARD_CAPTURE_OPPONENT, reward)) # Ensure reward stays between [-1, 1]

class DefensiveAgent(ApproximateQAgent):
  
  def registerInitialState(self, gameState):
      ApproximateQAgent.registerInitialState(self, gameState)
      walls = gameState.getWalls()
      
      if self.isRed: 
          opponent_start_x = self.center_x + 1
          opponent_end_x = self.width 
      else:
          opponent_start_x = 0
          opponent_end_x = self.center_x 

      self.legalPositions = []
      for x in range(opponent_start_x, opponent_end_x):
          for y in range(1, self.height - 1):
              if not walls[x][y]:
                  self.legalPositions.append((x, y))
              
      self.beliefs = {}
      for oppIndex in self.getOpponents(gameState):
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      self.lastNoisyDistances = None

      self.defensive_food_pos = self.getFoodYouAreDefending(gameState).asList()
      
      # Patrol points near the center line
      self.patrol_points = []
      patrol_x = self.center_x - 1 if self.isRed else self.center_x + 1
      for y in [6, 7, 8, 9]:
          if not gameState.hasWall(patrol_x, y): self.patrol_points.append((patrol_x, y))


  def initialize_uniform_belief(self):
      belief = util.Counter()
      if not self.legalPositions: return belief 
      prob = 1.0 / len(self.legalPositions)
      for p in self.legalPositions: belief[p] = prob
      return belief
      
  def elapse_time(self, oppIndex, gameState): 
      # Simplistic transition model (assuming uniform random moves by opponent)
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
                  
                  is_crossing_back_red = self.isRed and next_x <= self.center_x - 1
                  is_crossing_back_blue = not self.isRed and next_x >= self.center_x
                  
                  if is_crossing_back_red or is_crossing_back_blue:
                      continue
                      
                  if nextPos == pos and not walls[pos[0]][pos[1]]:
                      possible_successors.append(nextPos)
                  elif nextPos != pos and nextPos in self.legalPositions:
                      possible_successors.append(nextPos)
              
              unique_successors = list(set(possible_successors))
              if not unique_successors: unique_successors = [pos] 
              
              transition_prob = 1.0 / len(unique_successors)
              for nextPos in unique_successors:
                  newBelief[nextPos] += prob * transition_prob
                      
      if newBelief.totalCount() > 0:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
      else:
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      
  def observe(self, oppIndex, gameState): 
      if gameState.getAgentPosition(oppIndex) is not None: 
          pos = gameState.getAgentPosition(oppIndex)
          newBelief = util.Counter()
          newBelief[pos] = 1.0
          self.beliefs[oppIndex] = newBelief
          return
          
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
      
      # Use the position with maximum probability (mode) as the best estimate
      max_prob = -1.0
      best_pos = None
      for pos, prob in belief.items():
          if prob > max_prob: max_prob = prob; best_pos = pos
      
      # Only return an estimate if the belief is relatively concentrated
      if max_prob > 0.005: return best_pos 
      return None
      
  def chooseAction(self, gameState):
      for oppIndex in self.getOpponents(gameState):
          oppState = gameState.getAgentState(oppIndex)
          
          if oppState.isPacman:
              # Opponent is an invader, track/filter
              self.elapse_time(oppIndex, gameState)
              self.observe(oppIndex, gameState)
          elif gameState.getAgentPosition(oppIndex) is not None:
              # Opponent is a visible ghost, set belief to known position (done in observe)
              self.observe(oppIndex, gameState)
          else:
              # Opponent is an invisible ghost, reset belief to uniform (simplification)
              self.beliefs[oppIndex] = self.initialize_uniform_belief()
              
      return ApproximateQAgent.chooseAction(self, gameState)

  def cacheSpecificDistances(self, gameState, myPos):
      
      enemies = [gameState.getAgentState(i) for i in self.getOpponents(gameState)]
      invaders = [a.getPosition() for a in enemies if a.isPacman and a.getPosition() != None]
      self.dist_cache['invader_dists'] = {pos: self.getMazeDistance(myPos, pos) for pos in invaders}
      
      estimated_targets = []
      if len(invaders) == 0:
          for oppIndex in self.getOpponents(gameState):
              est_pos = self.get_estimated_position(oppIndex)
              
              if est_pos is not None:
                  is_on_my_side = (self.isRed and est_pos[0] < self.center_x) or (not self.isRed and est_pos[0] > self.center_x - 1)
                  if is_on_my_side:
                      estimated_targets.append(est_pos)

      self.dist_cache['filter_dists'] = {pos: self.getMazeDistance(myPos, pos) for pos in estimated_targets}

      self.dist_cache['patrol_dists'] = {p: self.getMazeDistance(myPos, p) for p in self.patrol_points}
      
      if self.defensive_food_pos:
          self.dist_cache['min_defensive_food_dist'] = min([self.getMazeDistance(myPos, food) for food in self.defensive_food_pos])
      else:
          self.dist_cache['min_defensive_food_dist'] = float('inf')


  def getFeatures(self, state, action):
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    
    if myPos is None: return features 

    features['bias'] = ApproximateQAgent.getFeatures(self, state, action)['bias']
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    # Teammate Distance (Normalized)
    teammate_dist = self.dist_cache.get('teammate_dist', MAX_MAZE_DIST)
    features['teammateDistance_norm'] = (MAX_MAZE_DIST - teammate_dist) / MAX_MAZE_DIST 
    features['teammateIsPacman'] = 1.0 if teammate_state.isPacman else 0.0

    # 1. Opponent/Invader Features
    invaders = self.dist_cache['invader_dists']
    features['numInvaders'] = float(len(invaders)) 
    
    if len(invaders) > 0:
      min_dist = min([self.getMazeDistance(myPos, pos) for pos in invaders.keys()])
      if min_dist > 0: 
          # Normalized: 0 (far) to 1 (near) - chase motive (weight must be positive)
          features['chase_scaled'] = (MAX_MAZE_DIST - min_dist) / MAX_MAZE_DIST
          # Linear proximity feature (0-1 range, 1 is min_dist=1)
          features['invaderProximity_chase'] = 1.0 - (min_dist / MAX_MAZE_DIST)
    
    # 2. Inferred Target Features (CRITICAL: Aligned with Reflex generalEnemyDistance)
    estimated_targets = self.dist_cache['filter_dists']
    if len(invaders) == 0 and len(estimated_targets) > 0:
        min_est_dist = min([self.getMazeDistance(myPos, pos) for pos in estimated_targets.keys()])
        
        if min_est_dist > 0: 
            # Normalized: 0 (far) to 1 (near) - chase motive (weight must be positive)
            features['filter_scaled'] = (MAX_MAZE_DIST - min_est_dist) / MAX_MAZE_DIST
            # Linear proximity feature (0-1 range)
            features['invaderProximity_filter'] = 1.0 - (min_est_dist / MAX_MAZE_DIST) 
            
    # 3. Status Features
    features['isGhost'] = 1.0 if not myState.isPacman else 0.0 
    features['isScared'] = 1.0 if myState.scaredTimer > 0 else 0.0 
    
    # 4. Defensive Food Proximity (Normalized, 0-1 range)
    if self.defensive_food_pos:
        min_food_dist = min(self.defensive_food_pos, key=lambda p: self.getMazeDistance(myPos, p))
        dist_to_food = self.getMazeDistance(myPos, min_food_dist)
        # Normalized: 0 (far) to 1 (near)
        features['distanceToDefensiveFood_norm'] = (MAX_MAZE_DIST - dist_to_food) / MAX_MAZE_DIST 
        
    # 5. Patrolling (Max-Distance Scaled)
    if len(invaders) == 0 and len(estimated_targets) == 0 and self.patrol_points:
        successor_pos = successor.getAgentPosition(self.index)
        if successor_pos in self.patrol_points:
            features['atPatrolBottleneck'] = 1.0 
        else:
            min_patrol_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
            # Normalized: 0 (far) to 1 (near) - C - dist trick (weight must be positive)
            features['distanceToPatrolPoint_scaled'] = (MAX_MAZE_DIST - min_patrol_dist) / MAX_MAZE_DIST
        
    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)
    
    myState = state.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    
    # --- Patrol Dense Reward (Low priority) ---
    if (self.patrol_points and len([a for a in self.getOpponents(state) if state.getAgentState(a).isPacman]) == 0):
        
        myPos = myState.getPosition()
        successor_pos = successor.getAgentPosition(self.index)
        
        if myPos and successor_pos:
            current_min_dist = min([self.getMazeDistance(myPos, p) for p in self.patrol_points])
            next_min_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
            
            if next_min_dist < current_min_dist: reward += 0.05 
            elif successor_pos in self.patrol_points and successor_pos != myPos: reward += 0.1 
            
    # === Coordination/Chasing Rewards ===
    teammate_state = state.getAgentState(self.getTeammateIndex())
    if not myState.isPacman and teammate_state.isPacman: reward += 0.05 

    # 1. Capture Reward (CRITICAL: MAX REWARD)
    for i in self.getOpponents(state):
        enemy = state.getAgentState(i)
        nextEnemy = nextState.getAgentState(i)
        if enemy.isPacman and not nextEnemy.isPacman: 
            reward += REWARD_CAPTURE_OPPONENT 
    
    myPos = state.getAgentState(self.index).getPosition()
    invaders = [state.getAgentPosition(i) for i in self.getOpponents(state) if state.getAgentState(i).isPacman and state.getAgentPosition(i) is not None]
    
    # 2. Dense chase reward (CRITICAL: Normalized)
    if len(invaders) > 0 and myPos:
        old_min_dist = min([self.getMazeDistance(myPos, p) for p in invaders])
        new_min_dist = min([self.getMazeDistance(successor.getAgentPosition(self.index), p) for p in invaders])
        reward_boost = REWARD_MOVEMENT_BOOST if new_min_dist < old_min_dist else 0.0 
        reward += reward_boost

    # 3. Penalty Rewards (Food Loss: MAX PENALTY)
    food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    if food_defended_lost > 0: 
        reward += REWARD_FOOD_LOSS_PENALTY 

    return max(REWARD_FOOD_LOSS_PENALTY, min(REWARD_CAPTURE_OPPONENT, reward)) # Ensure reward stays between [-1, 1]