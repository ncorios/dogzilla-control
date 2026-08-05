# RL and PPO Theory

# Reinforcement Learning

## 0. Framing


## 1. The MDP
An MDP (Markov Decision Process) is the mathematical container for this loop.

### 1.1 The tuple
t = time t
s_t = state at t
o_t = observation at t
a_t = action at t
r_t = reward at t
θ = theta, neural network's weights
π_θ = pi theta, the policy. pi is the conventional letter for policy

MDP:
s = the state space, set of all possible states
a = the action space, the set of all possible actions
P = the transition function ( P(s' | s, a) ), the probability of landing in state s' given that you were in s and did a
R = the reward function, R(s,a)
γ = gamma, the discount factor. range 0-1. a coefficient that determines how much reward you get for a step in the future. almost always .99
ρ₀ = rho naught, the initial state distribution

G_t = sum of future reward, G_t = Σ_{k=0}^{∞} γ^k · r_{t+k}

J(θ) = E_{τ ~ π_θ} [ G_0 ]

tau is a trajectory, t ~ means "sampled from"
J of theta is the average total return you get when you run policy phi.

# Markov property
The M in MDP is the Markov property: the next state depends only on the current state and action, not on anything before it. If the state is fully observable, you have MDP. Dogzilla Env excludes many things for sim2real transfer, so this is a POMDP -- Partially Observable Markov Decision Proccess. 

## 2. Policies and value functions

### 2.1 Stochastic policy
*Why stochastic and not deterministic. What the Gaussian policy is: mean, log-std, how log-prob is computed over 12 action dims.*

### 2.2 V, Q, A
*Define all three. Write A in terms of Q and V. Say in one sentence what the advantage means physically.*

### 2.3 Bellman
*Bellman expectation equation for V^π. Why it matters for the critic.*

---

## 3. Policy gradients

### 3.1 Why not value-based (DQN etc.)
*The argmax problem in continuous 12-dim action space.*

### 3.2 The log-derivative trick
*Derive ∇J. Show where ∇log π comes from and why P (the dynamics) drops out.*

### 3.3 REINFORCE
*Write the estimator. Why is it correct but unusable?*

### 3.4 Baselines
*Prove a state-dependent baseline doesn't bias the gradient. Why V(s) is the natural choice.*

---

## 4. Actor-critic and GAE

### 4.1 The critic
*What it is, what it's trained on, what happens to the gradient's bias and variance.*

### 4.2 TD error
*Write δ_t. What is it an estimate of?*

### 4.3 n-step returns
*The bias-variance dial. Which end is which.*

### 4.4 GAE
*Write the GAE(γ,λ) sum. What λ=0 and λ=1 reduce to. Why λ=0.95 in practice.*

### 4.5 Truncation vs termination
*Why time-limit truncation must bootstrap and real termination must not. What breaks if you get it wrong — relate to the 1000-step episode cap.*

---

## 5. Why you need a trust region

### 5.1 The distribution shift problem
*Why a big policy step is worse in RL than in supervised learning. "The data comes from the policy" — expand.*

### 5.2 Importance sampling
*Write the ratio r_t(θ). What lets you reuse old data at all.*

### 5.3 TRPO in one paragraph
*The KL-constrained objective. Why it's a pain to implement.*

---

## 6. PPO

### 6.1 The clipped surrogate
*Write L^CLIP. Then explain the two cases (A>0, A<0) separately.*

### 6.2 Why `min` and not just `clip`
*The subtle one. What happens when the ratio has already moved in the bad direction. Answer this properly — it's the most common interview follow-up.*

### 6.3 The full loss
*L^CLIP, value loss, entropy bonus, and the coefficients. Signs.*

### 6.4 Multiple epochs on one batch
*What makes this legal. Where it stops being legal.*

### 6.5 What PPO is NOT
*Does the clip bound KL? Cite the honest answer.*

---

## 7. Implementation details that actually decide whether it works

*One line each on what it does and whether you used it.*

- Advantage normalization
- Observation normalization
- Reward / return scaling
- Orthogonal init + small policy-head gain
- State-independent log-std
- Learning rate annealing
- Gradient norm clipping
- Adam epsilon
- Value-loss clipping (and whether it's worth it)
- Vectorized envs / rollout length / minibatch size

*Then: the Engstrom result. What does it imply about "PPO vs TRPO"?*

---

## 8. Hyperparameters

*Table: name, your value, what it controls, what going too high/too low looks like.*

γ · λ · clip ε · lr · epochs · minibatch · rollout length · num envs · vf_coef · ent_coef · max_grad_norm

---

## 9. Diagnostics — reading a training run

*For each: what it measures, healthy range, what a bad value tells you to change.*

- approx KL
- clip fraction
- explained variance
- entropy
- value loss
- episode return / length

*Then: your own rule about `reward_mean` not being comparable across versions. Justify it from first principles, not from experience.*

---

## 10. Reward design and failure modes

### 10.1 Goodhart / reward hacking
*The survival-bonus exploit. Why termination conditions are reward shaping in disguise.*

### 10.2 Action space design
*Residual actions around the stand keyframe. Why this mattered more than any algorithmic change. Frame it as an exploration-prior argument.*

### 10.3 Local vs global optima
*The gallop. Why it's the optimum of the reward you wrote, not a training failure. What term would change it and why you didn't add one.*

### 10.4 Simplest-reward-wins
*State the empirical claim and its limits.*

---

## 11. The rest of the landscape

*Two or three sentences each, and when you'd pick it over PPO.*

- SAC
- TD3 / DDPG
- DreamerV3 / model-based
- Behavior cloning
- GAIL / AMP / DeepMimic
- Teacher-student privileged distillation (RMA)

*Then: where the chameleon/AMP direction would have slotted in.*

---

## 12. Sim-to-real

*Domain randomization, actuator modeling, the reality gap in your XML specifically. What you did not do and what you'd do first.*

---

## 13. Things I can't defend yet

*Running list. Be ruthless. This section is the point of the document.*


# Reading PPO Training Output + Tuning — DogEnv  

Run TensorBoard:
```bash
cd ~/dogzilla-control/controllers/ppo
tensorboard --logdir tb_logs
```
-
## PART 1 — The four lines that matter, in order

1. `ep_len_mean` → is it surviving?
2. `reward_forward` → is it actually moving forward?
3. `explained_varoance` → is it learning at all, or is the machinery broken?
4. `video` → what is it ACTUALLY doing? (ground truth)

The console number hints. The video is truth.

---

## PART 2 — rollout/ (the behavior — look here first)

### `ep_rew_mean` — average total reward per episode
Never read raw because: its a sum of terms, and terms that are meant to compliment forward movement cant dominate.
A high value can mean walked well OR survived well by staying still/ going in circles. Decompose it + watch video.

### `ep_len_mean` — steps before episode ends
how long before episodes end, should climb to 100

---

## PART 3 — train/ (the learning machinery)

### `explained_variance` — critic prediction quality (0=useless, 1=perfect)
It measures how well the critic predicts actual results. should climb to 1

### `std` — the policy's action-distribution spread (exploration)
spead of the action distribution, should be high early on and decrease, if it gets flat it means the policy isnt commiting. sharpens with lower ent_coef or decay learning rate, not more steps

### `approx_kl` / `clip_fraction` / `clip_range` — the "don't change too fast" safety
~0.01–0.03 = controlled, healthy updates. Spiking >0.1 = policy lurching, unstable (lower learning rate).
~0.1–0.3 = normal. Consistently >0.5 = updates constantly hitting the brake (lower the learning_rate).
These answer "is training stable," not "is it walking."

### `value_loss` / `loss` / `policy_gradient_loss`
"Is the math healthy," not "is it walking." Largish value_loss early is expected.

### `learning_rate` / `n_updates` — ____.
value_loss etc. — largish value_loss early is normal (critic still learning).
learning_rate / n_updates — config echo + a counter; ignore for reading progress.

## PART 4 — time/ (speed, not quality)
`fps` high = parallel envs working. 

---

## PART 5 — The reward breakdown (TensorBoard, per-term curves)

rewards ( that you should keep always ):
forward: learning to move if high, farming survival if low
survive: high means upright, low means dying fast
smoothness: if very negative, it means joints are thrashing
y_drift: small = good, staying near center.


tweak with weights, understand failure modes

failure modes:
forward: too high causes lunging, too low causes standing
survive: opposite of forward
smoothness: too high causes the robot to barely move
y_drift: a bit weird. too high can cause either standstill or it will turn 90 degrees and then cease moving as any movement is a penalty. too low and you have drift if gait is assymetrical/strange



---

## PART 6 — Hyperparameters (what they are + how to tune)

> A hyperparameter is a setting you choose BEFORE training that the learning
> process does NOT adjust itself. (Weights are learned; hyperparameters are set.)

| Hyperparameter | What it controls | Too high | Too low | Sane range |
|total_timesteps| how long it trains | wasted compute/ brittle policy| undertrained, erratic, uncommited| 5-50M steps.
|n_envs. parallel experience + actual wall clock speed. range should be physical cores. i use 8 bc m4 chip has 12 and 4 should be used for physics and computer processes. diff cores have different purposes
learning_rate: weight update, step size. too high is super unstable and erratic. noisy. too low means your model learns very slow. 0.001-0.004 is a good range
n_steps: data collected per env per update. too high makes slower updates, too low is noisy and gives unstable gradients. 2048-2096 is a good range
batch size: mini batch per graident step. loo low gives noiser gradients. 64-512 is a good range.
ent_coef is exploration bonus. keeps std up, if its too high your model explores forever and never commits. too low, it collapses early and wont find the optimal gait.
gamma: future vs immediate reward. too high and it overvalues distant reward. too low = myopic
gae_lambda: advantage smoothing. honestly dont touch.
clip_range: ppo update clip. too high too aggresuve updates, too low its myopic. 0.1-0.2 is good

### The tuning decision tree (fill the symptom → lever)
- Symptom: no learning. explained variance not approaching 0 -> lower learnng rate, check that reward/env is working fine
- Symptom: erratic/noisy learning, lower learning rate
- Symptom: plateaued, std flat, won't sharpen: lower ent_coef
- Symptom: good deterministic but brittle stochastic: domain randomization + training noise. the whole point of rl is to give a good robust policy that works in a variety of situations. you need a robust policy otherwise you shouldbve just used pid/mpc. also rl dosnt need any data/ a model ig.
- Symptom: too slow wall-clock -> parallel envs, more n_envs
- Symptom: falls fast / lunges bring down forward reward.


