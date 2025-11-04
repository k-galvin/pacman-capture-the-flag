# KATE GALVIN

from captureAgents import CaptureAgent
import random, time, util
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
  A Q-Learning agent that learns weights for features.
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

  def registerInitialState(self, gameState):
    """
    Initialize weights, parameters, and other variables.
    """
    self.start = gameState.getAgentPosition(self.index)
    CaptureAgent.registerInitialState(self, gameState)
    self.totalFood = len(self.getFood(gameState).asList())
    self.numOpponents = len(self.getOpponents(gameState))
    self.loadWeights()

  def loadWeights(self):
    """
    Load weights from a JSON file.
    """
    try:
      with open(WEIGHT_PATH, 'r') as f:
        weights = json.load(f)
        self.weights_positive = util.Counter(weights.get('positive', {}))
        self.weights_negative = util.Counter(weights.get('negative', {}))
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
    weights = {
      'positive': self.weights_positive,
      'negative': self.weights_negative
    }
    with open(WEIGHT_PATH, 'w') as f:
      json.dump(weights, f)

  def getQValue(self, state, action):
    """
    Compute the Q-value for a state-action pair.
    """
    features = self.getFeatures(state, action)
    q_positive = features * self.weights_positive
    q_negative = features * self.weights_negative
    return q_positive + q_negative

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

    self.lastState = gameState
    self.lastAction = action

    return action

  def getFeatures(self, state, action):
    """
    Get features for a state-action pair.
    """
    features = util.Counter()
    features['bias'] = 1.0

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
      reward = self.getScore(nextState) - self.getScore(state)

      # Reward for eating food
      if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
          reward += 0.1

      # Penalty for being eaten
      myState = state.getAgentState(self.index)
      nextMyState = nextState.getAgentState(self.index)
      if myState.isPacman and not nextMyState.isPacman:
          if nextMyState.getPosition() == self.start:
              reward -= 1.0

      return reward

  def update(self, state, action, nextState, reward):
    """
    Update weights based on the transition.
    """
    features = self.getFeatures(state, action)
    old_value = self.getQValue(state, action)
    future_value = self.computeValueFromQValues(nextState)
    difference = (reward + self.discount * future_value) - old_value

    if difference > 0:
        for feature, value in features.items():
          self.weights_positive[feature] += self.alpha * difference * value
    else:
        for feature, value in features.items():
          self.weights_negative[feature] += self.alpha * difference * value

  def final(self, state):
    "Called at the end of each game."
    if TRAINING:
      self.saveWeights()
      print("Weights saved.")
    CaptureAgent.final(self, state)

class OffensiveAgent(ApproximateQAgent):
  """
  An agent that focuses on attacking.
  """
  def getFeatures(self, state, action):
    features = ApproximateQAgent.getFeatures(self, state, action)
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    max_maze_dist = state.data.layout.width + state.data.layout.height

    # Food features
    foodList = self.getFood(successor).asList()
    features['successorScore'] = -float(len(foodList)) / self.totalFood

    if len(foodList) > 0:
      minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
      features['distanceToFood'] = float(minDistance) / max_maze_dist

    # Ghost features
    enemies = [successor.getAgentState(i) for i in self.getOpponents(successor)]
    ghosts = [a for a in enemies if not a.isPacman and a.getPosition() != None]
    
    scared_ghosts = [g for g in ghosts if g.scaredTimer > 0]
    active_ghosts = [g for g in ghosts if g.scaredTimer == 0]

    if len(active_ghosts) > 0:
        dists = [self.getMazeDistance(myPos, a.getPosition()) for a in active_ghosts]
        min_dist = min(dists)
        if min_dist <= 5:
            features['distanceToGhost'] = float(min_dist) / max_maze_dist

    if len(scared_ghosts) > 0:
        dists = [self.getMazeDistance(myPos, a.getPosition()) for a in scared_ghosts]
        min_dist = min(dists)
        features['distanceToScaredGhost'] = float(min_dist) / max_maze_dist
        if min_dist <= 5:
            features['scaredGhost'] = 1.0

    # Carrying food feature
    features['isCarryingFood'] = 1.0 if myState.numCarrying > 0 else 0.0

    # Distance to home feature
    if myState.numCarrying > 0:
        features['distanceToHome'] = float(self.getMazeDistance(myPos, self.start)) / max_maze_dist

    # Power capsule feature
    capsules = self.getCapsules(successor)
    if len(capsules) > 0:
        minDistance = min([self.getMazeDistance(myPos, c) for c in capsules])
        features['distanceToPowerCapsule'] = float(minDistance) / max_maze_dist

    # Closest food feature
    if len(foodList) > 0:
        myPos_current = state.getAgentState(self.index).getPosition()
        minDistance_current = min([self.getMazeDistance(myPos_current, food) for food in self.getFood(state).asList()])
        minDistance_successor = min([self.getMazeDistance(myPos, food) for food in foodList])
        if minDistance_successor < minDistance_current:
            features['closestFood'] = 1.0

    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)

    # Reward for eating food
    if len(self.getFood(nextState).asList()) < len(self.getFood(state).asList()):
        reward += 0.1

    # Reward for returning food
    myState = state.getAgentState(self.index)
    nextMyState = nextState.getAgentState(self.index)
    if myState.isPacman and not nextMyState.isPacman:
        if myState.numCarrying > 0:
            reward += myState.numCarrying * 0.2 # Reward for each pellet returned

    # Penalty for being eaten
    if myState.isPacman and not nextMyState.isPacman:
        if nextMyState.getPosition() == self.start:
            reward -= 1.0
            
    # Reward for eating a scared ghost
    for i in self.getOpponents(state): 
      enemy = state.getAgentState(i)
      nextEnemy = nextState.getAgentState(i)
      if enemy.scaredTimer > 0 and nextEnemy.getPosition() == state.getInitialAgentPosition(i):
        reward += 1.0 
            
    return reward

class DefensiveAgent(ApproximateQAgent):
  """
  An agent that focuses on defending.
  """
  def getFeatures(self, state, action):
    features = ApproximateQAgent.getFeatures(self, state, action)
    successor = self.getSuccessor(state, action)
    myState = successor.getAgentState(self.index)
    myPos = myState.getPosition()
    max_maze_dist = state.data.layout.width + state.data.layout.height

    # Opponent features
    enemies = [successor.getAgentState(i) for i in self.getOpponents(successor)]
    invaders = [a for a in enemies if a.isPacman and a.getPosition() != None]
    features['numInvaders'] = float(len(invaders)) / self.numOpponents
    if len(invaders) > 0:
      dists = [self.getMazeDistance(myPos, a.getPosition()) for a in invaders]
      features['invaderDistance'] = float(min(dists)) / max_maze_dist

    # On defense feature
    features['onDefense'] = 1.0 if not myState.isPacman else 0.0

    return features

  def getReward(self, state, action, nextState):
    reward = ApproximateQAgent.getReward(self, state, action, nextState)

    # Reward for killing an invader
    enemies = [state.getAgentState(i) for i in self.getOpponents(state)]
    nextEnemies = [nextState.getAgentState(i) for i in self.getOpponents(nextState)]
    
    for enemy, nextEnemy in zip(enemies, nextEnemies):
        if enemy.isPacman and not nextEnemy.isPacman: # Pacman was eaten
            reward += 1.0
            
    return reward