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

# Set TRAINING to True while agents are learning, False if in deployment
# [!] Submit your final team with this set to False!
TRAINING = False

# Name of weights / any agent parameters that should persist between
# games. Should be loaded at the start of any game, training or otherwise
# --- FIX: Single combined weight file for both agents ---
WEIGHT_PATH = 'weights_KATE.json' 

# Hyperparameter Values
ALPHA = 0.05 
DISCOUNT = 0.98
EPSILON_START = 0.7 
EPSILON_END = 0.01
EPSILON_DECAY = 0.994 

# Feature and Reward Constants
START_PUSH_EPISODES = 20
CARRY_LIMIT = 5
NUM_PARTICLES = 100 
EXPLORATION_THRESHOLD = 5
EXPLORATION_BONUS = 0.005 
SPARSE_REWARD_ATTENUATION = 0.0 
MAX_MAZE_DIST = 40.0 

VISIBLE_CHASE_FACTOR = 2.5
INFERRED_CHASE_FACTOR = 1.5
SHOULD_RETURN_FACTOR = 3.0 
OFFENSE_FEATURE_BOOST = 2.5 
REWARD_DEPOSIT_FOOD = 1.0
REWARD_DEATH_PENALTY = -1.0
REWARD_CAPTURE_OPPONENT = 3.0 
REWARD_FOOD_LOSS_PENALTY = -1.0
REWARD_EAT_FOOD = 0.2 
REWARD_EAT_CAPSULE = 0.2
REWARD_MOVEMENT_BOOST = 0.25 
REWARD_MOVE_PENALTY = -0.4 

#################
# Team creation #
#################

def createTeam(firstIndex, secondIndex, isRed):
  """
  This function should return a list of two agents that will form the
  team, initialized using firstIndex and secondIndex as their agent
  index numbers.  isRed is True if the red team is being created, and
  will be False if the blue team is being created.
  As a potentially helpful development aid, this function can take
  additional string-valued keyword arguments ("first" and "second" are
  such arguments in the case of this function), which will come from
  the --redOpts and --blueOpts command-line arguments to capture.py.
  For the nightly contest, however, your team will be created without
  any extra arguments, so you should make sure that the default
  behavior is what you want for the nightly contest.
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
    self.weight_path = WEIGHT_PATH
    
    # --- FIX 1: Define unique role key for single file persistence ---
    # This key is used to store this agent's weights within the single JSON file.
    if isinstance(self, OffensiveAgent):
        self.role_key = "offense_weights"
    else:
        self.role_key = "defense_weights"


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
    Loads role-specific weights from the single, combined file using self.role_key.
    Checks for file existence to avoid noisy errors during first-time training.
    """
    all_weights = {}
    if os.path.exists(self.weight_path):
        try:
            with open(self.weight_path, 'r') as f:
                all_weights = json.load(f)
        except (IOError, json.JSONDecodeError):
            if TRAINING:
                print(f"WARNING: Weights file {self.weight_path} is corrupted. Starting fresh.")

    # Load only the weights associated with this agent's specific key
    if self.role_key in all_weights:
        self.weights = util.Counter(all_weights[self.role_key])
        if TRAINING:
            print(f"Loaded '{self.role_key}' agent weights from {self.weight_path}")
    else:
        self.weights = util.Counter()
        if TRAINING:
            print(f"No '{self.role_key}' weights found in {self.weight_path}. Starting fresh.")

  def saveWeights(self):
    """ 
    Saves the agent's weights to the single JSON file using a robust, 
    atomic-like read-modify-write pattern with a lock to prevent race conditions 
    and maintain stability across both policies.
    """
    
    # 1. Acquire Lock (Crucial for stability in multi-process training)
    lock_path = self.weight_path + '.lock'
    # Wait for the lock to be released (simple busy waiting)
    while os.path.exists(lock_path):
        time.sleep(0.01)

    try:
        # Create lock file
        with open(lock_path, 'w') as f:
            f.write(str(self.index))
            
        # 2. Read existing data
        all_weights = {}
        if os.path.exists(self.weight_path):
            try:
                with open(self.weight_path, 'r') as f:
                    all_weights = json.load(f)
            except:
                 # If read fails, assume empty dict but proceed
                 all_weights = {}
        
        # 3. Modify only this agent's data using its role key
        all_weights[self.role_key] = dict(self.weights)

        # 4. Write modified data to a temporary file
        temp_path = self.weight_path + '.tmp'
        with open(temp_path, 'w') as f:
            json.dump(all_weights, f, indent=4)
        
        # 5. Atomic Replace: rename the temporary file over the old one
        os.replace(temp_path, self.weight_path) 
        
        if TRAINING:
            print(f"Weights saved successfully for {self.role_key} to {self.weight_path}")

    except IOError as e:
        if TRAINING:
            print(f"ERROR: Could not save weights for {self.role_key}. Details: {e}")
    finally:
        # 6. Release Lock
        if os.path.exists(lock_path):
            os.remove(lock_path)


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
    
    # Dynamic Alpha Adjustment
    if TRAINING:
        if self.episodesSoFar <= 300:
            self.alpha = ALPHA
        elif self.episodesSoFar <= 700:
            self.alpha = ALPHA / 2
        else:
            self.alpha = ALPHA / 4

    # Update Distance Cache
    if myPos:
        self.dist_cache['myPos'] = myPos
        self.dist_cache['start_dist'] = self.getMazeDistance(myPos, self.start)
        
        teammate_pos = gameState.getAgentPosition(self.getTeammateIndex())
        self.dist_cache['teammate_dist'] = self.getMazeDistance(myPos, teammate_pos) if teammate_pos else float('inf')
        
        self.cacheSpecificDistances(gameState, myPos)

    # Q-Learning Update/Action Selection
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
        # Decays epsilon toward EPSILON_END using the calculated aggressive decay rate
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    return action
    
  def cacheSpecificDistances(self, gameState, myPos):
      """To be implemented by child classes for role-specific caching."""
      pass

  def getFeatures(self, state, action):
    # Overridden in subclasses to provide specific features
    features = util.Counter()
    return features

  def getSuccessor(self, gameState, action):
    """ Simple successor calculation without double-call. """
    return gameState.generateSuccessor(self.index, action)

  def getReward(self, state, action, nextState):
      """
      Base reward function. Subclasses should override this with their own specific reward logic.
      """
      return 0.0

  def update(self, state, action, nextState, reward):
    """
    Standard Q-Learning update rule applied to the single weights vector.
    Retains the performance-critical attribution/masking logic.
    """
    features = self.getFeatures(state, action)
    
    # We use the raw Q-value (features * weights), not the Q-value with exploration bonus
    old_value = features * self.weights
    future_value = self.computeValueFromQValues(nextState)
    
    # Calculate difference using the dynamically set alpha
    difference = (reward + self.discount * future_value) - old_value

    is_defensive_agent = isinstance(self, DefensiveAgent)
    is_offensive_agent = isinstance(self, OffensiveAgent)

    # Standard Q-Learning Update with masking
    for feature, value in features.items():
        # Attribution and Masking Logic
        
        # 1. Defensive Agent Masking (Masks all features used for defense)
        if is_defensive_agent and difference < 0:
             # ATTRIBUTION FIX: If the agent experienced a negative outcome,
             # don't blame the features that encourage core defensive behavior (like patrolling or chasing).
             # This prevents the agent from learning to be passive.
             if feature in ['isGhost', 'distanceToDefensiveFood_norm', 'distanceToPatrolPoint_scaled', 'atPatrolBottleneck', 'bias_defense', 'chase_scaled', 'invaderProximity_chase', 'teammateDistance_norm', 'filter_scaled', 'invaderProximity_filter']:
                 continue
        
        # 2. Offensive Agent Masking (Targeted Fix for Death Penalty)
        myState = state.getAgentState(self.index)
        nextMyState = nextState.getAgentState(self.index)
        died = myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start
        
        if is_offensive_agent and died and difference < 0:
            # ATTRIBUTION FIX: If the agent died, don't associate the death penalty
            # with features that encourage seeking food or capsules. This helps prevent
            # the agent from becoming too timid to go on offense.
            if feature in ['distanceToClosestFood_norm', 'eatsFood', 'distanceToCapsule_norm', 'numCarrying', 'isLoadedInvader']:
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

    features['bias_offense'] = 1.0 
    
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_state = successor.getAgentState(self.getTeammateIndex())
        
    features['teammateCarryingFood'] = 1.0 if teammate_state.numCarrying > 0 else 0.0
    features['teammateOnDefense'] = 1.0 if not teammate_state.isPacman else 0.0

    threatening_ghost_pos = [pos for pos, dist in self.dist_cache['ghost_dists'].items() 
        if state.getAgentState(self.getOpponents(state)[0]).scaredTimer == 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer == 0] 
    is_threatened = len(threatening_ghost_pos) > 0
    
    if is_threatened:
        min_ghost_dist = min([self.getMazeDistance(myPos, pos) for pos in threatening_ghost_pos])
        # This feature becomes active if the agent is carrying food (since returning is a priority)
        # or if a ghost gets very close (distance < 3), creating an immediate need to react.
        # It's scaled to be higher when the ghost is closer.
        if (myState.numCarrying > 0 or min_ghost_dist < 3) and min_ghost_dist <= 5: 
            features['ghostProximity_threat'] = (1.0 - (min_ghost_dist / 5.0))
            
    food_active = not (is_threatened and myState.isPacman)
    capsule_active = food_active 
    
    # --- CORE OFFENSIVE FEATURES ---
    # These features are only active if the agent is not a threatened Pacman.
    # This prevents the agent from greedily seeking food/capsules when it should be fleeing.
    
    # Food Collection (Normalized Distance Feature)
    if food_active and self.dist_cache['food_dists']:
        foodList = self.getFood(state).asList()
        if foodList:
            minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
            # This feature is boosted to strongly incentivize moving towards food.
            features['distanceToClosestFood_norm'] = ((MAX_MAZE_DIST - minDistance) / MAX_MAZE_DIST) * OFFENSE_FEATURE_BOOST
    
    # This binary feature fires only on the turn an agent eats food.
    # It provides a strong, immediate signal for a successful action.
    if len(self.getFood(state).asList()) > len(self.getFood(successor).asList()) and food_active: features['eatsFood'] = 1.0 * OFFENSE_FEATURE_BOOST
        
    # --- RETURN HOME LOGIC ---
    features['numCarrying'] = float(myState.numCarrying) / CARRY_LIMIT
    features['isLoadedInvader'] = 1.0 if myState.isPacman and myState.numCarrying > 0 else 0.0

    # The agent is incentivized to return home as soon as it has at least one pellet.
    should_return = myState.numCarrying >= 1 
    if should_return:
        dist_to_start = self.getMazeDistance(myPos, self.start)
        # This feature has a strong multiplier, making returning home the dominant behavior
        # once the agent is carrying food.
        features['distanceToStart_carrying_norm'] = ((MAX_MAZE_DIST - dist_to_start) / MAX_MAZE_DIST) * SHOULD_RETURN_FACTOR
        
    # Scared Ghost & Capsule Logic
    scared_ghosts = [pos for pos, dist in self.dist_cache['ghost_dists'].items() 
        if state.getAgentState(self.getOpponents(state)[0]).scaredTimer > 0 or state.getAgentState(self.getOpponents(state)[1]).scaredTimer > 0]
    if len(scared_ghosts) > 0:
        min_scared_dist = min([self.getMazeDistance(myPos, pos) for pos in scared_ghosts])
        features['scaredGhostProximity_norm'] = (MAX_MAZE_DIST - min_scared_dist) / MAX_MAZE_DIST
        
    if capsule_active and self.dist_cache['capsule_dists']:
        minDistance = min([self.getMazeDistance(myPos, c) for c in self.dist_cache['capsule_dists'].keys()])
        features['distanceToCapsule_norm'] = (MAX_MAZE_DIST - minDistance) / MAX_MAZE_DIST
        
    return features

  def getReward(self, state, action, nextState):
    reward = 0.0
    myState = state.getAgentState(self.index)
    nextMyState = nextState.getAgentState(self.index)
    myPos = state.getAgentPosition(self.index)
    successor_pos = nextState.getAgentPosition(self.index)

    # Early-game "Start Push" logic to encourage exploration
    if TRAINING and self.episodesSoFar < START_PUSH_EPISODES and myPos and successor_pos:
        current_dist_to_start = self.getMazeDistance(myPos, self.start)
        next_dist_to_start = self.getMazeDistance(successor_pos, self.start)
        if next_dist_to_start > current_dist_to_start:
            reward += 0.02
        elif next_dist_to_start < current_dist_to_start and current_dist_to_start < 5:
            reward -= 0.02

    if myPos is None or successor_pos is None:
        return max(REWARD_DEATH_PENALTY, min(REWARD_CAPTURE_OPPONENT, reward))

    threatening_ghost_indices = [g for g in self.getOpponents(state)
        if not state.getAgentState(g).isPacman and
           state.getAgentPosition(g) is not None and
           self.getMazeDistance(myPos, state.getAgentPosition(g)) <= 5]
    is_threatened = len(threatening_ghost_indices) > 0

    # Return Home Incentive
    if myState.numCarrying >= 1:
        current_dist = self.getMazeDistance(myPos, self.start)
        next_dist = self.getMazeDistance(successor_pos, self.start)
        if next_dist < current_dist:
            reward += REWARD_MOVEMENT_BOOST

    # Food Chasing Incentive
    if myState.numCarrying == 0:
        foodList = self.getFood(state).asList()
        if foodList:
            current_min_dist = min([self.getMazeDistance(myPos, food) for food in foodList])
            next_min_dist = min([self.getMazeDistance(successor_pos, food) for food in foodList])
            if next_min_dist < current_min_dist:
                reward += REWARD_MOVEMENT_BOOST

    # Fleeing Threat
    if is_threatened and myState.isPacman:
        # Find the closest threatening ghost to the agent's current position.
        closest_ghost_pos = min([state.getAgentPosition(g) for g in threatening_ghost_indices], key=lambda pos: self.getMazeDistance(myPos, pos))
        if closest_ghost_pos:
            current_ghost_dist = self.getMazeDistance(myPos, closest_ghost_pos)
            next_ghost_dist = self.getMazeDistance(successor_pos, closest_ghost_pos)
            # If the next action increases the distance to the closest ghost, grant a reward.
            if next_ghost_dist > current_ghost_dist:
                # The reward is larger if the ghost is very close, creating a strong incentive to flee.
                flee_multiplier = 2.0 if current_ghost_dist < 3 else 0.5
                reward += REWARD_MOVEMENT_BOOST * flee_multiplier

    # Sparse Rewards
    if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
        reward += REWARD_EAT_FOOD
    if len(self.getCapsules(nextState)) < len(self.getCapsules(state)):
        reward += REWARD_EAT_CAPSULE

    # Deposit Food Reward
    # This reward is given when the agent successfully returns to its side while carrying food.
    if myState.isPacman and not nextMyState.isPacman and myState.numCarrying > 0:
        reward += REWARD_DEPOSIT_FOOD
        # An additional bonus is given based on the number of pellets carried,
        # encouraging the agent to deliver larger loads.
        reward += myState.numCarrying * 0.1

    # Death Penalty
    if myState.isPacman and not nextMyState.isPacman and nextMyState.getPosition() == self.start:
        reward += REWARD_DEATH_PENALTY

    return max(REWARD_DEATH_PENALTY, min(REWARD_CAPTURE_OPPONENT, reward))

class DefensiveAgent(ApproximateQAgent):
  
  def registerInitialState(self, gameState):
      ApproximateQAgent.registerInitialState(self, gameState)
      walls = gameState.getWalls()
      
      if self.isRed:
          # Correctly define legal positions for the particle filter on our (Red) side
          start_x = 0
          end_x = self.center_x
      else:
          # Correctly define legal positions for the particle filter on our (Blue) side
          start_x = self.center_x
          end_x = self.width

      self.legalPositions = []
      for x in range(start_x, end_x):
          for y in range(self.height):
              if not walls[x][y]:
                  self.legalPositions.append((x, y))
              
      self.beliefs = {}
      for oppIndex in self.getOpponents(gameState):
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      self.lastNoisyDistances = None

      self.defensive_food_pos = self.getFoodYouAreDefending(gameState).asList()
      
      # Define strategic patrol zones (bottlenecks) near the center line to intercept invaders.
      # These are crucial positions the agent will guard when idle.
      self.patrol_points = []
      patrol_x = self.center_x - 1 if self.isRed else self.center_x + 1
      
      # Define zones by y-coordinates, adjusted for the specific map layout to cover key entry points.
      top_zone = [1, 2, 3]
      mid_zone = [6, 7, 8, 9]
      bot_zone = [12, 13, 14]
      
      # Add valid patrol points from each zone
      for y in top_zone:
          if not gameState.hasWall(patrol_x, y):
              self.patrol_points.append((patrol_x, y))
      for y in mid_zone:
          if not gameState.hasWall(patrol_x, y):
              self.patrol_points.append((patrol_x, y))
      for y in bot_zone:
          if not gameState.hasWall(patrol_x, y):
              self.patrol_points.append((patrol_x, y))

      # If for some reason no points were added (e.g., a different map), fall back to the full line
      if not self.patrol_points:
          for y in range(self.height):
              if not gameState.hasWall(patrol_x, y):
                  self.patrol_points.append((patrol_x, y))


  def initialize_uniform_belief(self):
      belief = util.Counter()
      if not self.legalPositions: return belief 
      prob = 1.0 / len(self.legalPositions)
      for p in self.legalPositions: belief[p] = prob
      return belief
      
  def elapse_time(self, oppIndex, gameState): 
      # This method updates the agent's belief about an opponent's position over time.
      # It simulates the opponent's possible movements, spreading out the belief probability.
      newBelief = util.Counter()
      currentBelief = self.beliefs[oppIndex]
      walls = gameState.getWalls()

      # Iterate over each position the opponent could be in.
      for pos, prob in currentBelief.items():
          if prob > 0:
              # Get all possible next positions from the current position.
              possible_successors = []
              for action in [game.Directions.NORTH, game.Directions.EAST, game.Directions.SOUTH, game.Directions.WEST, game.Directions.STOP]:
                  dx, dy = game.Actions.directionToVector(action)
                  next_x, next_y = int(pos[0] + dx), int(pos[1] + dy)
                  nextPos = (next_x, next_y)
                  
                  if not walls[next_x][next_y]:
                    possible_successors.append(nextPos)
              
              # Assume a uniform probability of moving to any of the valid successor positions.
              unique_successors = list(set(possible_successors))
              if not unique_successors: unique_successors = [pos] # Stay in place if no moves are possible
              
              transition_prob = 1.0 / len(unique_successors)
              for nextPos in unique_successors:
                  newBelief[nextPos] += prob * transition_prob
                      
      if newBelief.totalCount() > 0:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
      else:
          # If something goes wrong, reset to a uniform belief.
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      
  def observe(self, oppIndex, gameState): 
      # This method updates the belief distribution based on new observations.
      
      # Case 1: The opponent is directly visible.
      # The belief is collapsed to a single point with 100% certainty.
      if gameState.getAgentPosition(oppIndex) is not None: 
          pos = gameState.getAgentPosition(oppIndex)
          newBelief = util.Counter()
          newBelief[pos] = 1.0
          self.beliefs[oppIndex] = newBelief
          return
          
      # Case 2: The opponent is not visible.
      # We use the noisy distance reading to update our belief.
      noisyDistance = gameState.getAgentDistances()[oppIndex]
      currentBelief = self.beliefs[oppIndex]
      newBelief = util.Counter()
      myPos = gameState.getAgentPosition(self.index)
      
      if myPos is None: return
          
      # Update the probability of each possible position based on the likelihood
      # that the noisy distance reading matches the true distance to that position.
      for pos, prob in currentBelief.items():
          if prob > 0:
              trueDistance = self.getMazeDistance(myPos, pos)
              likelihood = gameState.getDistanceProb(trueDistance, noisyDistance)
              newBelief[pos] = prob * likelihood
                  
      if newBelief.totalCount() == 0:
          # If no positions seem plausible, reset to a uniform belief.
          self.beliefs[oppIndex] = self.initialize_uniform_belief()
      else:
          newBelief.normalize()
          self.beliefs[oppIndex] = newBelief
          
  def get_estimated_position(self, oppIndex):
      # Returns the most likely position from the belief distribution.
      belief = self.beliefs[oppIndex]
      if not belief: return None
      
      # Find the position with the highest probability.
      max_prob = -1.0
      best_pos = None
      for pos, prob in belief.items():
          if prob > max_prob: max_prob = prob; best_pos = pos
      
      # Only return the position if the belief is reasonably confident.
      # This threshold prevents chasing after very uncertain beliefs.
      if max_prob > 0.02: return best_pos 
      return None
      
  def chooseAction(self, gameState):
      # --- Particle Filter Update Cycle ---
      # Before choosing an action, update the belief distribution for each opponent.
      for oppIndex in self.getOpponents(gameState):
          oppState = gameState.getAgentState(oppIndex)
          
          # If the opponent is an invader (Pacman on our side), we need to track it.
          if oppState.isPacman:
              self.elapse_time(oppIndex, gameState) # 1. Predict opponent's next move
              self.observe(oppIndex, gameState)     # 2. Update belief with new observation
          # If the opponent is visible but not an invader, we still update our belief to be certain.
          elif gameState.getAgentPosition(oppIndex) is not None:
              self.observe(oppIndex, gameState)
          # If the opponent is not visible and not an invader, we have no information, so reset belief.
          else:
              self.beliefs[oppIndex] = self.initialize_uniform_belief()
              
      # After updating beliefs, use the standard Q-learning action selection.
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

    features['bias_defense'] = 1.0 
    
    if action == game.Directions.STOP: features['isGoingToStop'] = 1.0
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]: features['reverseAction'] = 1.0
        
    teammate_state = successor.getAgentState(self.getTeammateIndex())
    
    # Teammate Distance (Normalized)
    teammate_dist = self.dist_cache.get('teammate_dist', MAX_MAZE_DIST)
    features['teammateDistance_norm'] = (MAX_MAZE_DIST - teammate_dist) / MAX_MAZE_DIST 
    features['teammateIsPacman'] = 1.0 if teammate_state.isPacman else 0.0

    # Opponent/Invader Features
    current_invaders = [a for a in self.getOpponents(state) if state.getAgentState(a).isPacman and state.getAgentState(a).getPosition() is not None]
    successor_invaders = [a for a in self.getOpponents(successor) if successor.getAgentState(a).isPacman and successor.getAgentState(a).getPosition() is not None]

    if len(current_invaders) > len(successor_invaders):
        features['capturesInvader'] = 1.0

    features['numInvaders'] = float(len(successor_invaders))
    
    visible_invader_distances = self.dist_cache['invader_dists']
    if len(visible_invader_distances) > 0:
        closest_invader_pos = min(visible_invader_distances, key=visible_invader_distances.get)
        maze_dist = visible_invader_distances[closest_invader_pos]
        
        if maze_dist > 0:
            # This feature encourages the agent to close the gap with the invader using the true maze distance.
            # It's strongly boosted to make chasing a high priority.
            features['chaseMazeDist'] = ((MAX_MAZE_DIST - maze_dist) / MAX_MAZE_DIST) * VISIBLE_CHASE_FACTOR
            
            # This feature provides a more general sense of "map control" by using the raw Manhattan distance.
            # It helps the agent position itself favorably even if the direct path is long.
            manhattan_dist = util.manhattanDistance(myPos, closest_invader_pos)
            features['chaseManhattanDist'] = ((MAX_MAZE_DIST - manhattan_dist) / MAX_MAZE_DIST)
            
    # Post-Capture Reset Feature
    # If a capture just occurred, strongly incentivize returning to the patrol line
    elif len(current_invaders) > 0 and len(successor_invaders) == 0 and self.patrol_points:
        min_patrol_dist = min([self.getMazeDistance(myPos, p) for p in self.patrol_points])
        features['postCaptureReset'] = (MAX_MAZE_DIST - min_patrol_dist) / MAX_MAZE_DIST
    
    # Inferred Target Features (Uses filtered position when no invaders are visible)
    estimated_targets = self.dist_cache['filter_dists']
    if len(visible_invader_distances) == 0 and len(estimated_targets) > 0:
        min_est_dist = min([self.getMazeDistance(myPos, pos) for pos in estimated_targets.keys()])
        
        if min_est_dist > 0: 
            # These features drive the agent toward the estimated invader position, boosted by the new factor
            features['filter_scaled'] = ((MAX_MAZE_DIST - min_est_dist) / MAX_MAZE_DIST) * INFERRED_CHASE_FACTOR
            features['invaderProximity_filter'] = (1.0 - (min_est_dist / MAX_MAZE_DIST)) * INFERRED_CHASE_FACTOR
            
    # Status Features
    features['isGhost'] = 1.0 if not myState.isPacman else 0.0 
    features['isScared'] = 1.0 if myState.scaredTimer > 0 else 0.0 
    
    # --- IDLE BEHAVIOR FEATURES ---
    # These features are only active when no threat is detected (no visible or estimated invaders).
    # They guide the agent to a useful standby position.
    if len(visible_invader_distances) == 0 and len(estimated_targets) == 0:
        # 1. Guard the closest food pellet on our side.
        if self.defensive_food_pos:
            min_food_dist = min(self.defensive_food_pos, key=lambda p: self.getMazeDistance(myPos, p))
            dist_to_food = self.getMazeDistance(myPos, min_food_dist)
            features['distanceToDefensiveFood_norm'] = (MAX_MAZE_DIST - dist_to_food) / MAX_MAZE_DIST 
            
        # 2. Patrol the strategic bottlenecks. This is the primary idle behavior.
        if self.patrol_points:
            successor_pos = successor.getAgentPosition(self.index)
            # A binary feature to reward being exactly at a patrol point.
            if successor_pos in self.patrol_points:
                features['atPatrolBottleneck'] = 1.0 
            # A scaled feature to encourage moving towards the patrol line.
            else:
                min_patrol_dist = min([self.getMazeDistance(successor_pos, p) for p in self.patrol_points])
                features['distanceToPatrolPoint_scaled'] = (MAX_MAZE_DIST - min_patrol_dist) / MAX_MAZE_DIST
        
    return features

  def getReward(self, state, action, nextState):
    reward = 0.0
    myState = state.getAgentState(self.index)
    successor = self.getSuccessor(state, action)
    myPos = myState.getPosition()
    successor_pos = successor.getAgentPosition(self.index)

    # Penalty for stopping or reversing
    if action == game.Directions.STOP:
        reward += REWARD_MOVE_PENALTY
    if self.lastChosenAction is not None and action == game.Directions.REVERSE[self.lastChosenAction]:
        reward += REWARD_MOVE_PENALTY

    # Sparse Rewards
    # A large reward is given for capturing an invader.
    captured_invaders = [
        opp_idx for opp_idx in self.getOpponents(state)
        if state.getAgentState(opp_idx).isPacman and not nextState.getAgentState(opp_idx).isPacman
    ]
    if captured_invaders:
        reward += REWARD_CAPTURE_OPPONENT

    # A penalty is given if the opponent manages to eat food we are defending.
    food_defended_lost = len(self.getFoodYouAreDefending(state).asList()) - len(self.getFoodYouAreDefending(nextState).asList())
    if food_defended_lost > 0:
        reward += REWARD_FOOD_LOSS_PENALTY

    # Dense Rewards
    if myPos and successor_pos:
        invaders = [state.getAgentPosition(i) for i in self.getOpponents(state) if state.getAgentState(i).isPacman and state.getAgentPosition(i) is not None]
        
        # Shaped chase reward for closing distance to visible invaders
        if len(invaders) > 0:
            old_min_dist = min([self.getMazeDistance(myPos, p) for p in invaders])
            new_min_dist = min([self.getMazeDistance(successor_pos, p) for p in invaders])
            if new_min_dist < old_min_dist:
                reward += REWARD_MOVEMENT_BOOST  # Base reward for getting closer
                
                # Bonus rewards for getting into the "kill zone" based on distance thresholds
                for dist_threshold, bonus in [(3, 0.3), (2, 0.4)]:
                    if new_min_dist < dist_threshold:
                        reward += bonus
        
    # Clamp the reward to the specified bounds
    return max(REWARD_FOOD_LOSS_PENALTY, min(REWARD_CAPTURE_OPPONENT, reward))