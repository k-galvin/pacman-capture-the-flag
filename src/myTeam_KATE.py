from captureAgents import CaptureAgent
import random, time, util
from game import Directions
import game
import json

##################
# Game Constants #
##################

TRAINING = True
WEIGHT_PATH = 'weights_KATE.json'
ALPHA = 0.1  # Learning rate
DISCOUNT = 0.9  # Discount factor
EPSILON = 0.1  # Exploration rate

#################
# Team creation #
#################

def createTeam(firstIndex, secondIndex, isRed):
  """
  This function should return a list of two agents that will form the
  team, initialized using firstIndex and secondIndex as their agent
  index numbers. The first agent is the defender, the second is the attacker.
  """
  return [
    ApproximateQAgent(firstIndex, role='defense'),
    ApproximateQAgent(secondIndex, role='offense')
  ]

##########
# Agents #
##########

class ApproximateQAgent(CaptureAgent):
  """
  A Q-Learning agent that learns weights for features.
  """
  def __init__(self, index, role='balanced'):
    CaptureAgent.__init__(self, index)
    self.role = role

  def registerInitialState(self, gameState):
    """
    Initialize weights, parameters, and other variables.
    """
    CaptureAgent.registerInitialState(self, gameState)
    self.weights = util.Counter()
    self.loadWeights()

    # Q-learning parameters
    self.alpha = ALPHA
    self.discount = DISCOUNT
    self.epsilon = EPSILON

    # Keep track of the last state and action
    self.lastState = None
    self.lastAction = None

    # Dynamically calculate total food on opponent's side for normalization
    self.totalOpponentFood = len(self.getFood(gameState).asList())

  def loadWeights(self):
    """
    Load weights from a JSON file.
    """
    try:
      with open(WEIGHT_PATH, 'r') as f:
        self.weights = util.Counter(json.load(f))
      if TRAINING:
        print("Weights loaded from", WEIGHT_PATH)
    except (IOError, json.JSONDecodeError):
      if TRAINING:
        print("No weights file found. Starting with empty weights.")
      pass

  def saveWeights(self):
    """
    Save weights to a JSON file.
    """
    with open(WEIGHT_PATH, 'w') as f:
      json.dump(self.weights, f)

  def getQValue(self, state, action):
    """
    Compute the Q-value for a state-action pair.
    """
    features = self.getFeatures(state, action)
    return features * self.weights

  def computeValueFromQValues(self, state):
    """
    Returns max_action Q(state,action)
    where the max is over legal actions. If there are no legal actions,
    return 0.0.
    """
    legalActions = state.getLegalActions(self.index)
    if not legalActions:
      return 0.0
    return max([self.getQValue(state, action) for action in legalActions])

  def computeActionFromQValues(self, state):
    """
    Compute the best action to take in a state. If there are no legal actions,
    return None.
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

    return random.choice(best_actions) if best_actions else None

  def chooseAction(self, gameState):
    """
    Choose an action using epsilon-greedy strategy.
    """
    # Update weights from the previous transition
    if self.lastState is not None and TRAINING:
        reward = self.getReward(self.lastState, self.lastAction, gameState)
        self.update(self.lastState, self.lastAction, gameState, reward)

    # Choose next action
    legalActions = gameState.getLegalActions(self.index)
    action = None
    if legalActions:
      if util.flipCoin(self.epsilon) and TRAINING:
        action = random.choice(legalActions)
      else:
        action = self.computeActionFromQValues(gameState)

    # Update last state and action
    self.lastState = gameState
    self.lastAction = action

    return action

  def getFeatures(self, state, action):
    """
    Get features for a state-action pair.
    """
    features = util.Counter()
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    max_maze_dist = state.data.layout.width + state.data.layout.height

    # Feature 1: Bias
    features['bias'] = 1.0

    # Feature for STOP action
    if action == Directions.STOP:
        features['stop'] = 1.0

    # Determine if current agent is a Pacman or Ghost
    is_pacman = myState.isPacman
    features['isPacman'] = 1.0 if is_pacman else 0.0

    # Add role-specific features
    if self.role == 'offense':
        features['isOffensiveAgent'] = 1.0
    elif self.role == 'defense':
        features['isDefensiveAgent'] = 1.0

    # Score feature, normalized by total food on the map
    if self.totalOpponentFood > 0:
        features['score'] = float(self.getScore(successor)) / self.totalOpponentFood

    # --- Features for Pacman (Offensive) ---
    if is_pacman:
        foodList = self.getFood(successor).asList()
        
        # Feature for being near winning by capturing pellets
        features['isNearWin'] = 1.0 if len(foodList) <= 2 else 0.0

        # Proximity to closest food to eat
        if foodList:
            minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
            features['proximityToFood'] = 1.0 - (float(minDistance) / max_maze_dist)

        # Fraction of total food pellets carried
        if self.totalOpponentFood > 0:
            features['fractionOfFoodCarried'] = float(myState.numCarrying) / self.totalOpponentFood

        # Proximity to home side (for returning food)
        minDistToHome = float('inf')
        if self.red: # Red team, home is left side
            for x in range(state.data.layout.width // 2):
                for y in range(state.data.layout.height):
                    if not state.hasWall(x, y):
                        dist = self.getMazeDistance(myPos, (x, y))
                        if dist is not None and dist < minDistToHome:
                            minDistToHome = dist
        else: # Blue team, home is right side
            for x in range(state.data.layout.width // 2, state.data.layout.width):
                for y in range(state.data.layout.height):
                    if not state.hasWall(x, y):
                        dist = self.getMazeDistance(myPos, (x, y))
                        if dist is not None and dist < minDistToHome:
                            minDistToHome = dist
        if minDistToHome != float('inf'):
            features['proximityToHome'] = 1.0 - (float(minDistToHome) / max_maze_dist)

        # Distance to nearest active (non-scared) ghost opponent
        minActiveGhostDistance = float('inf')
        # Proximity to nearest scared ghost opponent
        minScaredGhostDistance = float('inf')

        for opponentIndex in self.getOpponents(successor):
            opponentState = successor.getAgentState(opponentIndex)
            if not opponentState.isPacman and opponentState.getPosition() is not None: # Opponent is a Ghost
                dist = self.getMazeDistance(myPos, opponentState.getPosition())
                if dist is not None:
                    if opponentState.scaredTimer == 0: # Active Ghost
                        if dist < minActiveGhostDistance:
                            minActiveGhostDistance = dist
                    else: # Scared Ghost
                        if dist < minScaredGhostDistance:
                            minScaredGhostDistance = dist

        if minActiveGhostDistance != float('inf'):
            features['distanceToActiveGhost'] = float(minActiveGhostDistance) / max_maze_dist # Larger is better
        if minScaredGhostDistance != float('inf'):
            features['proximityToScaredGhost'] = 1.0 - (float(minScaredGhostDistance) / max_maze_dist)

    # --- Features for Ghost (Defensive) ---
    else: # is a Ghost
        # Proximity to nearest invading Pacman opponent
        minInvaderDistance = float('inf')
        for opponentIndex in self.getOpponents(successor):
            opponentState = successor.getAgentState(opponentIndex)
            if opponentState.isPacman and opponentState.getPosition() is not None: # Opponent is a Pacman (invader)
                dist = self.getMazeDistance(myPos, opponentState.getPosition())
                if dist is not None and dist < minInvaderDistance:
                    minInvaderDistance = dist
        if minInvaderDistance != float('inf'):
            features['proximityToInvader'] = 1.0 - (float(minInvaderDistance) / max_maze_dist)

    return features

  def getSuccessor(self, gameState, action):
    """
    Finds the next successor which is a grid position (location tuple).
    """
    successor = gameState.generateSuccessor(self.index, action)
    pos = successor.getAgentState(self.index).getPosition()
    if pos != util.nearestPoint(pos):
      # Illegal move, stay put
      return successor.generateSuccessor(self.index, action)
    else:
      return successor

  def getReward(self, state, action, nextState):
      """
      Calculate the reward for a transition.
      """
      reward = 0
      myState = state.getAgentState(self.index)
      nextStateMyState = nextState.getAgentState(self.index)
      nextPos = nextStateMyState.getPosition()

      # Small penalty for each step to encourage efficiency
      reward -= 0.01

      # Reward for eating food
      if self.getFood(state)[int(nextPos[0])][int(nextPos[1])]:
          reward += 0.2

      # Reward for returning food to home side
      if myState.isPacman and not nextStateMyState.isPacman: # Was Pacman, now a ghost (returned home)
          if self.totalOpponentFood > 0:
              reward += 0.7 * (myState.numCarrying / self.totalOpponentFood)

      # Penalty for being eaten by an opponent
      if not nextStateMyState.isPacman and myState.isPacman and nextPos == state.getInitialAgentPosition(self.index):
          reward -= 1.0 # This is the worst outcome, so keep it as a strong penalty

      # Reward for eating a scared opponent
      for opponentIndex in self.getOpponents(nextState):
          opponentState = nextState.getAgentState(opponentIndex)
          if not opponentState.isPacman and opponentState.scaredTimer > 0 and nextPos == opponentState.getPosition():
              reward += 0.7

      # --- Proximity Rewards/Penalties ---
      # Get distances to opponents in the next state
      minActiveGhostDistance = float('inf')
      minScaredGhostDistance = float('inf')
      minInvaderDistance = float('inf')

      for opponentIndex in self.getOpponents(nextState):
          opponentState = nextState.getAgentState(opponentIndex)
          if opponentState.getPosition() is not None:
              dist = self.getMazeDistance(nextPos, opponentState.getPosition())
              if dist is not None:
                  if opponentState.isPacman: # Opponent is an invader
                      if dist < minInvaderDistance:
                          minInvaderDistance = dist
                  else: # Opponent is a Ghost
                      if opponentState.scaredTimer == 0: # Active Ghost
                          if dist < minActiveGhostDistance:
                              minActiveGhostDistance = dist
                      else: # Scared Ghost
                          if dist < minScaredGhostDistance:
                              minScaredGhostDistance = dist

      # For Pacman:
      if nextStateMyState.isPacman:
          # Penalty for being close to active ghosts (Temporarily disabled to encourage exploration)
          # if minActiveGhostDistance <= 2:
          #     reward -= 0.8 * (1 - (minActiveGhostDistance / 2.0))
          # Reward for being close to scared ghosts
          if minScaredGhostDistance <= 2:
              reward += 0.5 * (1 - (minScaredGhostDistance / 2.0))

      # For Ghost:
      else: # is a Ghost
          # Reward for being close to invaders
          if minInvaderDistance <= 2:
              reward += 0.5 * (1 - (minInvaderDistance / 2.0))

      # Ensure reward stays strictly within [-1, 1]
      reward = max(-1.0, min(1.0, reward))

      return reward


  def update(self, state, action, nextState, reward):
    """
    Update weights based on the transition.
    """
    features = self.getFeatures(state, action)
    old_value = self.getQValue(state, action)
    future_value = self.computeValueFromQValues(nextState)
    difference = (reward + self.discount * future_value) - old_value

    for feature, value in features.items():
      self.weights[feature] += self.alpha * difference * value

  def final(self, state):
    "Called at the end of each game."
    # Save weights at the end of the game if training
    if TRAINING:
      self.saveWeights()
      print("Weights saved.")
    # call the base-class final method
    CaptureAgent.final(self, state)
