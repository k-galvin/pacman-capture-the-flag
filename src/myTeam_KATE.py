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

def createTeam(firstIndex, secondIndex, isRed,
               first = 'ApproximateQAgent', second = 'ApproximateQAgent'):
  """
  This function should return a list of two agents that will form the
  team, initialized using firstIndex and secondIndex as their agent
  index numbers.
  """
  return [eval(first)(firstIndex), eval(second)(secondIndex)]

##########
# Agents #
##########

class ApproximateQAgent(CaptureAgent):
  """
  A Q-Learning agent that learns weights for features.
  """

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

    # Feature 1: Bias
    features['bias'] = 1.0

    # Feature 2: Distance to closest food
    foodList = self.getFood(successor).asList()
    myPos = successor.getAgentState(self.index).getPosition()
    if foodList:
      minDistance = min([self.getMazeDistance(myPos, food) for food in foodList])
      features['distanceToFood'] = float(minDistance) / (state.data.layout.width * state.data.layout.height)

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
      myPos = state.getAgentState(self.index).getPosition()
      nextPos = nextState.getAgentState(self.index).getPosition()

      # Reward for eating food
      if self.getFood(state)[int(nextPos[0])][int(nextPos[1])]:
          reward += 1.0

      # Small penalty for each step to encourage efficiency
      reward -= 0.1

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
