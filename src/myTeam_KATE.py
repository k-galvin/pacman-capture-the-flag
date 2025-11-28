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

TRAINING = False # <--- MUST BE TRUE for retraining
# CRITICAL: MODERATE, BALANCED SETTINGS FOR STABILITY
ALPHA = 0.05
DISCOUNT = 0.98
EPSILON = 0.09 # Reduced exploration, focuses on exploiting policy
EPSILON_DECAY = 0.9995 # Standard decay rate
START_PUSH_EPISODES = 20
CARRY_LIMIT = 5
NUM_PARTICLES = 100 
EXPLORATION_THRESHOLD = 5
EXPLORATION_BONUS = 0.5
# ### CRITICAL UPDATE ### Set to 0.0 to ensure large rewards/penalties have full impact.
SPARSE_REWARD_ATTENUATION = 0.0 

# Custom Constants
MAX_MAZE_DIST = 40.0 
WEIGHT_PATH = 'weights_KATE.json' 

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
    
    self.alpha = ALPHA
    self.discount = DISCOUNT
    self.epsilon = EPSILON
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
    """
    Loads a single set of weights. If old split weights exist, merge them.
    """
    try:
      with open(WEIGHT_PATH, 'r') as f:
        weights_data = json.load(f)
        
        if 'weights' in weights_data:
            self.weights = util.Counter(weights_data.get('weights', {}))
        elif 'positive' in weights_data or 'negative' in weights_data:
            print("Merging old reward-split weights into single policy...")
            
            w_pos = util.Counter(weights_data.get('positive', {}))
            w_neg = util.Counter(weights_data.get('negative', {}))
            
            merged_weights = w_pos.copy()
            for key, value in w_neg.items():
                merged_weights[key] += value
            self.weights = merged_weights
            
        else:
             if TRAINING:
                print("Weights file found but empty. Starting with empty weights.")
                
      if TRAINING:
        print(f"Weights loaded from {WEIGHT_PATH}")
        
    except (IOError, json.JSONDecodeError):
      if TRAINING:
        print("No weights file found. Starting with empty weights.")


  def saveWeights(self):
    """
    Saves the single set of weights.
    """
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
    return max([self.getQValue(state, action) for action in legalActions])

  def computeActionFromQValues(self, state):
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
        
    return random.choice(best_actions) 

  def chooseAction(self, gameState):
    myPos = gameState.getAgentPosition(self.index)
    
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
        self.epsilon = max(0.01, self.epsilon * EPSILON_DECAY)

    return action
    
  def cacheSpecificDistances(self, gameState, myPos):
      """To be implemented by child classes for role-specific caching."""
      pass

  def getFeatures(self, state, action):
    features = util.Counter()
    features['bias'] = 1.0 
    return features

  def getSuccessor(self, gameState, action):
    successor = gameState.generateSuccessor(self.index, action)
    pos = successor.getAgentState(self.index).getPosition()
    if pos != util.nearestPoint(pos):
      return successor.generateSuccessor(self.index, action)
    else:
      return successor

  def getReward(self, state, action, nextState):
      reward = 0.0

      if action == game.Directions.STOP:
          reward -= 0.02 
      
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
    old_value = self.getQValue(state, action)
    future_value = self.computeValueFromQValues(nextState)
    difference = (reward + self.discount * future_value) - old_value

    # ### CRITICAL UPDATE ### Attenuation logic is effectively disabled by 
    # setting SPARSE_REWARD_ATTENUATION = 0.0 in constants.
    # The large reward/penalty is used at full magnitude.
    # We remove the attenuation block entirely since the constant is 0.0.

    is_defensive_agent = isinstance(self, DefensiveAgent)
    food_defended_lost = 0
    if is_defensive_agent:
        food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())


    # Standard Q-Learning Update
    for feature, value in features.items():
        if value < 0:
            continue
        
        # --- AGGRESSIVE FEATURE MASKING LOGIC ---
        if is_defensive_agent and difference < 0:
            # 1. Mask chasing/filter features on ANY negative outcome
            if feature in ['invaderProximity_chase', 'chase_scaled', 'invaderProximity_filter', 'filter_scaled']:
                 continue 
            # 2. Mask non-critical defense features if the penalty is food loss
            # This is critical to prevent the agent from associating home proximity with getting scored on.
            if food_defended_lost > 0 and feature in ['teammateDistance', 'isGhost']:
                 continue
        
        self.weights[feature] += self.alpha * difference * value
        
        # Enforce [-1, 1] constraint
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
        
    teammate_pos = successor.getAgentPosition(self.getTeammateIndex())
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    if teammate_pos is not None:
        teammate_dist = self.getMazeDistance(myPos, teammate_pos)
        if teammate_dist > 0: features['teammateDistance'] = 1.0 / teammate_dist 
        features['teammateCarryingFood'] = 1.0 if teammate_state.numCarrying > 0 else 0.0
        features['teammateOnDefense'] = 1.0 if not teammate_state.isPacman else 0.0

    threatening_ghosts = [pos for pos, dist in self.dist_cache['ghost_dists'].items() if state.getAgentState(self.getOpponents(state)[0]).scaredTimer == 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer == 0] 
    is_threatened = len(threatening_ghosts) > 0
    
    if is_threatened:
        min_ghost_dist = min([self.getMazeDistance(myPos, pos) for pos in threatening_ghosts])
        if min_ghost_dist <= 5: 
            features['ghostProximity_threat'] = 1.0 - (min_ghost_dist / 5.0)
            
    food_active = not (is_threatened and myState.isPacman)
    capsule_active = food_active 

    # --- OFFENSIVE LOGIC ---
    
    # 3. Food Collection (BOOSTED MAGNITUDE)
    if food_active and self.dist_cache['food_dists']:
        minDistance = min([self.getMazeDistance(myPos, food) for food in self.dist_cache['food_dists'].keys()])
        if minDistance > 0: 
            # ### CRITICAL UPDATE ### Increased magnitude to force quicker food acquisition
            features['distanceToClosestFood'] = 10.0 / minDistance 
    if len(self.getFood(state).asList()) > len(self.getFood(successor).asList()) and food_active: features['eatsFood'] = 1.0
            
    # 4. Return Home Logic (BOOSTED MAGNITUDE)
    features['numCarrying'] = float(myState.numCarrying) / CARRY_LIMIT
    features['isLoadedInvader'] = 1.0 if myState.isPacman and myState.numCarrying > 0 else 0.0

    # ### CRITICAL UPDATE ### Prioritize return after 1 pellet to break tie games
    should_return = myState.numCarrying >= 1 
    if should_return:
        dist_to_start = self.getMazeDistance(myPos, self.start)
        if dist_to_start > 0: 
            # ### CRITICAL UPDATE ### Increased magnitude to force quick return
            features['distanceToStart_carrying'] = 10.0 / dist_to_start 
        else: features['distanceToStart_carrying'] = 10.0
            
    # 5. Scared Ghost & Capsule Logic
    scared_ghosts = [pos for pos, dist in self.dist_cache['ghost_dists'].items() if state.getAgentState(self.getOpponents(state)[0]).scaredTimer > 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer == 0]
    if len(scared_ghosts) > 0:
        min_scared_dist = min([self.getMazeDistance(myPos, pos) for pos in scared_ghosts])
        if min_scared_dist > 0: features['scaredGhostProximity'] = 1.0 / min_scared_dist
        
    if capsule_active and self.dist_cache['capsule_dists']:
        minDistance = min([self.getMazeDistance(myPos, c) for c in self.dist_cache['capsule_dists'].keys()])
        if minDistance > 0: features['distanceToCapsule'] = 1.0 / minDistance
            
    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)

    myState = state.getAgentState(self.index)
    nextMyState = nextState.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    myPos = state.getAgentPosition(self.index)
    successor_pos = successor.getAgentPosition(self.index)
    
    if myPos is None or successor_pos is None: return reward

    threatening_ghost_indices = [g for g in self.getOpponents(state) 
        if not state.getAgentState(g).isPacman and 
           state.getAgentPosition(g) is not None and 
           self.getMazeDistance(myPos, state.getAgentPosition(g)) <= 5]
    is_threatened = len(threatening_ghost_indices) > 0
    
    # 1. Return Home Incentive 
    # ### CRITICAL UPDATE ### Boosted dense reward to force return after 1 pellet
    if myState.numCarrying >= 1:
        current_dist = self.getMazeDistance(myPos, self.start)
        next_dist = self.getMazeDistance(successor_pos, self.start)
        if next_dist < current_dist: reward += 1.0 # Increased from 0.5
        
    # 2. Food Chasing Incentive (BOOSTED)
    if myState.numCarrying == 0:
        foodList = self.getFood(state).asList()
        if foodList:
            current_min_dist = min([self.getMazeDistance(myPos, food) for food in foodList])
            next_min_dist = min([self.getMazeDistance(successor_pos, food) for food in foodList])
            reward_boost = 0.5 if next_min_dist < current_min_dist else 0.0 # Increased from 0.25
            reward += reward_boost
            
    # 3. Fleeing Threat
    if is_threatened and myState.isPacman:
        closest_ghost_idx = min(threatening_ghost_indices, key=lambda g: self.getMazeDistance(myPos, state.getAgentPosition(g)))
        closest_ghost_pos = state.getAgentPosition(closest_ghost_idx)
        if closest_ghost_pos:
            current_ghost_dist = self.getMazeDistance(myPos, closest_ghost_pos)
            next_ghost_dist = self.getMazeDistance(successor_pos, closest_ghost_pos)
            if next_ghost_dist > current_ghost_dist: reward += 0.5 

    # --- Sparse Achievement Rewards ---
    if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
        reward += 0.5 
        
    if len(self.getCapsules(nextState)) < len(self.getCapsules(state)):
        reward += 0.4 

    # 4. Deposit Food Reward (CRITICAL: INCREASED FLAT BONUS)
    if myState.isPacman and not nextMyState.isPacman:
        if myState.numCarrying > 0:
            reward += 1.0 
            reward += myState.numCarrying * 0.5 
            
    # 5. Death Penalty (MAXIMUM PENALTY)
    if myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start:
        reward -= 1.0 

    return max(-1.0, min(1.0, reward)) # Ensure reward stays between [-1, 1]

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
                  
                  if self.isRed and next_x <= self.center_x - 1: 
                      continue
                  if not self.isRed and next_x >= self.center_x: 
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
      max_prob = -1.0
      best_pos = None
      for pos, prob in belief.items():
          if prob > max_prob: max_prob = prob; best_pos = pos
      
      if max_prob > 0.001: return best_pos 
      return None
      
  def chooseAction(self, gameState):
      for oppIndex in self.getOpponents(gameState):
          oppState = gameState.getAgentState(oppIndex)
          if oppState.isPacman or gameState.getAgentPosition(oppIndex) is None: 
              self.elapse_time(oppIndex, gameState)
              self.observe(oppIndex, gameState)
          else:
              # Reset belief if opponent is a ghost and visible/unobservable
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
              if est_pos is not None and self.getMazeDistance(est_pos, self.start) < self.getMazeDistance(self.start, gameState.getInitialAgentPosition(oppIndex)):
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
        
    teammate_pos = successor.getAgentPosition(self.getTeammateIndex())
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    if teammate_pos is not None:
        teammate_dist = self.getMazeDistance(myPos, teammate_pos)
        if teammate_dist > 0: features['teammateDistance'] = 1.0 / teammate_dist 
        features['teammateIsPacman'] = 1.0 if teammate_state.isPacman else 0.0

    # 1. Opponent/Invader Features
    invaders = self.dist_cache['invader_dists']
    features['numInvaders'] = float(len(invaders)) 
    
    if len(invaders) > 0:
      min_dist = min([self.getMazeDistance(myPos, pos) for pos in invaders.keys()])
      if min_dist > 0: 
          features['chase_scaled'] = 1.0 - (min_dist / MAX_MAZE_DIST) 
          features['invaderProximity_chase'] = 1.0 / min_dist 
    
    # 2. Inferred Target Features
    estimated_targets = self.dist_cache['filter_dists']
    if len(invaders) == 0 and len(estimated_targets) > 0:
        min_est_dist = min([self.getMazeDistance(myPos, pos) for pos in estimated_targets.keys()])
        
        if min_est_dist > 0: 
            features['filter_scaled'] = 1.0 - (min_est_dist / MAX_MAZE_DIST)
            features['invaderProximity_filter'] = 1.0 / min_est_dist 
            
    # 3. Status Features
    features['isGhost'] = 1.0 if not myState.isPacman else 0.0 
    features['isScared'] = 1.0 if myState.scaredTimer > 0 else 0.0 
    
    # 4. Defensive Food Proximity (Critical for food loss attribution)
    min_food_dist = self.getMazeDistance(myPos, min(self.defensive_food_pos, key=lambda p: self.getMazeDistance(myPos, p)))
    if min_food_dist <= 5:
         features['nearDefensiveFood'] = 1.0 - (min_food_dist / 5.0) 
            
    # 5. Patrolling (Max-Distance Scaled)
    if len(invaders) == 0 and len(estimated_targets) == 0 and self.patrol_points:
        successor_pos = successor.getAgentPosition(self.index)
        if successor_pos in self.patrol_points:
            features['atPatrolBottleneck'] = 1.0 
        else:
            min_patrol_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
            # ### CRITICAL FIX ### Use Max-Distance Scaling and Normalization
            # This feature will learn a positive weight and correctly pull the agent towards the patrol point.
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

    # 1. Capture Reward
    for i in self.getOpponents(state):
        enemy = state.getAgentState(i)
        nextEnemy = nextState.getAgentState(i)
        if enemy.isPacman and not nextEnemy.isPacman: 
            # ### CRITICAL UPDATE ### Boosted Capture Reward
            reward += 3.0 
    
    myPos = state.getAgentState(self.index).getPosition()
    invaders = [state.getAgentPosition(i) for i in self.getOpponents(state) if state.getAgentState(i).isPacman and state.getAgentPosition(i) is not None]
    
    # 2. Dense chase reward (CRITICAL: BOOSTED)
    if len(invaders) > 0 and myPos:
        old_min_dist = min([self.getMazeDistance(myPos, p) for p in invaders])
        new_min_dist = min([self.getMazeDistance(successor.getAgentPosition(self.index), p) for p in invaders])
        reward_boost = 0.8 if new_min_dist < old_min_dist else 0.0 
        reward += reward_boost

    # 3. Penalty Rewards (Food Loss: MAX PENALTY)
    food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    if food_defended_lost > 0: 
        # ### CRITICAL UPDATE ### Reset to -1.0 for stability, matching max negative clamping
        reward -= 1.0 

    return max(-1.0, min(1.0, reward)) # Ensure reward stays between [-1, 1]