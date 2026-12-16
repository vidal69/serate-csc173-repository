# Ask, Verify, Teach: Deep RL

Pair number: —

- Partner 1: Vidal (student ID: 2023-0120, AI tool: Claude Pro)
- Partner 2: Ronan (student ID: 2023-0638, AI tool: DeepSeek V4.1 Flash)
- Partner 3 (group of 3 only):

---

## Warm-up (each partner, before comparing)

**Partner 1:**
- W1: Only a reward, one number saying how good its last action was. Nobody tells it which action was the right one, so it has to work that out by trying.
- W2: γ ≈ 0.84 (10 × γ⁹ = 2 → γ⁹ = 0.2 → γ ≈ 0.836; above that it waits for the +10, below it takes the +2)
- W3: I would take the longer path through the middle. With a 10% slip, walking next to a cliff means a slip can cost a big penalty, and the middle route avoids that, so its expected reward is higher even though it takes more steps.

**Partner 2:**
- W1: One number — the reward for the action it just took. Nobody tells it the right action, so it has to work out which moves were good from the scores alone.
- W2: γ ≈ 0.84 (10 × γ⁹ = 2 → γ⁹ = 0.2 → γ ≈ 0.836; above that it waits for the +10, below it takes the +2)
- W3: Take the longer path through the middle. Every move slips 10% of the time, and next to a cliff a slip costs a large negative reward, so the safer route has the higher expected value even though it is longer.

---

## Station A. The RL problem (Partner 1, slides 3–8)

**Explore**
- A1: First reached the trophy in **episode 8** (57 steps). It reached the trophy **10 times out of the last 10 at episode 25** (episodes 16–25 all succeeded, exploration ε had dropped to 0.08). The final route takes **16 steps**, the shortest path the slide shows. The demo is random, so a different run gives slightly different episode numbers.
- A2: Trajectory: S₀ (level start), A₀ = Right, R₁ = 0, S₁ (enemy ahead), A₁ = Jump, R₂ = +1, S₂ (coin above), A₂ = Jump, R₃ = +5, S₃ (pipe ahead), A₃ = Right, R₄ = 0, S₄ (flag in sight), A₄ = Right, R₅ = +10, S₅ (episode ends). **Total reward = 16** (0 + 1 + 5 + 0 + 10).
- A3: The switch from *Feast later* to *Snack now* is at **γ ≈ 0.836** (slide text). At γ = 0.8: G(snack) = 2.00, G(feast) = 10 × 0.134 = **1.34**, so Snack now. At γ = 0.9: G(snack) = 2.00, G(feast) = 10 × 0.387 = **3.87**, so Feast later.

**Verify** (each checkable AI answer, ✅/❌ and why)
- ✅ Markov property + γ analogy: chess (the board is enough, slide 7's own example) is a correct "holds" case. A ball's position from one photo without its speed is a correct "does not hold" case. The γ analogy (a reward you wait for is worth less, like money that arrives later) matches slide 8: at γ = 0.9 the +10 nine steps away is worth 3.87 and beats the +2, at γ = 0.8 it is worth only 1.34 and loses.
- ✅ G₀ = 11.511. Term by term with a calculator: 0 + 0.9 × 1 + 0.81 × 5 + 0.729 × 0 + 0.6561 × 10 = 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511.
- ✅ Why Rₜ₊₁ and not Rₜ: the reward is the environment's response to action Aₜ, so it arrives together with the next state Sₜ₊₁. It is checked against slide 6, which says "Reward (Rt+1) … received after the action At is taken", and against the A2 trajectory, where A₀ is followed by R₁.
- ✅ Trial and error: the slide 5 robot failed in 7 of its first 7 episodes, first succeeded in episode 8 and then got steadily better. That matches "learns by trying and getting feedback", but it is no proof the AI was right about everything it said.

**Summary (3 bullets, own words)**
1. An RL agent has no teacher: it looks at the state, picks an action, and the environment sends back a reward and a new state. The reward is the only learning signal, so the robot learned the maze by failing first (first trophy in episode 8) and only got the 16-step route after about 25 episodes.
2. The reward for action Aₜ is written Rₜ₊₁ because it comes back with the next state, so the trajectory reads S₀, A₀, R₁, S₁, A₁, R₂ and so on.
3. The return Gₜ adds up all future rewards, each one multiplied by γ for every step of waiting. With the +2 now vs +10 nine steps later example, γ below about 0.836 makes the agent take the +2, and above it the agent waits for the +10.

**Quiz question for Partner 2** (answer at the bottom of this file): On slide 8, with γ = 0.8, which does the agent prefer, Snack now or Feast later, and what are G(snack) and G(feast)?

---

## Station B. Agent components (Partner 2, slides 10–13)

**Explore**
- B1: With a fresh page, Sample 100 under Deterministic: Right 100, Up 0, Left 0, Down 0. Then Reset and Sample 100 twice under Stochastic at π(Right∣s₅) = 0.7: 65/35, then 71/29. A third run gave 70/30 — an exact 70, which happens about 9% of the time. The demo's RNG is seeded, so this same sequence replays on a fresh load.
- B2: At π = 0.50 the grid draws two arrows at s₅, Right 0.50 and Up 0.50. At π = 1.00 the Up arrow disappears and only Right 1.00 is left. Left and Down stay at 0.00 the whole time — the slider only moves probability between Right and Up.
- B3: Every step costs −1, so a cell's value is minus its number of steps to the trophy. The cell next to the trophy is −1; the agent's start cell is −7, seven steps out; and −8 is the far cell, eight steps away.

**Verify**
- ✅ Vπ vs Qπ: correct. V averages the return over the actions the policy might take; Q conditions on taking one specific action first, then following π. And the reason Q needs no transition model — being able to compare the four action values directly, instead of averaging over where each action might send you — is the same point the slide makes.
- ❌ "70 out of 100 will be Right": wrong, because every sample is a random draw, not a quota. The runs came out 65, 71 and 70 — two misses and one lucky exact hit, P(exactly 70) ≈ 9%. Slide 11's own note says the counts land "near 70 / 30 but never exactly", and that note overstates it, since one of my three runs did land on 70. The AI gave the expected value as a certain count.
- ✅ Model-free: correct for the no-map robot, which only ever sees (s, a, r, s′). To become model-based it needs the transition model P(s′∣s,a) and the reward model R(s,a), exactly as slide 13 defines them.

**Summary (3 bullets, own words)**
1. A policy turns a state into an action: a deterministic one always picks the same action, a stochastic one gives a distribution to sample from, and sampling it a hundred times gives about the expected split rather than that exact split — 70 came up once in three runs, roughly a 9% chance each time.
2. V scores a state alone, Q scores a state together with the first action — and because the action is already in Q's index, an agent with Q can pick the highest action value without knowing the transition probabilities, while an agent with only V has to average over them.
3. The model is whether the agent knows how the environment responds: model-based means it has P and R and can plan, model-free means it learns from experience tuples (s, a, r, s′).

**Quiz question for Partner 1** (answer at the bottom of this file): On slide 11 the sampler is set to π(Right∣s₅) = 0.7 and you sample 100 actions. Is the count of Right actions exactly 70 or about 70 — and why?

---

## Station C. Grid World by hand (Partner 1, slides 15–20)

**Explore**
- C1: From **s₈**, Right × 100: **93 went as intended** (to s₉), 7 slipped; the average reward was 9.30 (the expected 90 / 9.0 with random luck). From **s₃**, Right × 100: 91 hit the wall, average reward **−0.91**. It is negative because s₃ is in the top-right corner, so Right pushes into the edge 90% of the time (−1 and the agent stays), and the 10% slips go to s₆ and s₂, which give 0. The expected reward is about 0.9 × (−1) = −0.9. These counts vary from run to run.
- C2: The four action values for s₈ (first sweep, all V = 0): **Right 9.00, Up 0.50, Left 0.50, Down −0.57**.
- C3: Slip 10%, γ = 0.9, no cliff (converged after 15 sweeps): **V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78**. With **s₆ is a cliff** ticked (converged after 17 sweeps): **V(s₃) = 4.67** and the arrow in s₃ points **Left** (without the cliff it points Down).

**Verify**
- ✅ Q(s₈, a) from the AI: Right = 0.9 × (10 + 0.9 × 0) + 0.05 × 0 + 0.05 × 0 = **9.0**; Up = 0.9 × 0 + 0.05 × 0 + 0.05 × 10 = **0.5**; Left = 0.9 × 0 + 0.05 × 0 + 0.05 × 10 = **0.5**; Down = 0.9 × (−1) + 0.033 × 0 + 0.033 × 0 + 0.033 × 10 = **−0.567**. All four match my C2 numbers (and the slide 18 numbers).
- ✅ Cliff explanation: with s₆ a cliff the value of Down from s₃ becomes 0.9 × (−10) + 0.1 × 0.9 × V(s₂) = −9 + 0.63 = **−8.37**, while Left stays safe at **4.67**. That matches what I saw in C3 (arrow flips from Down to Left, V(s₃) falls to 4.67). A slip next to the cliff is too costly, so the agent takes the longer route.
- ✅ Slide 19 with the cliff on, clicking s₃ gives **Q(s₃, Down) = −8.370**, **Q(s₃, Left) = 4.666**, **Q(s₃, Right) = Q(s₃, Up) = 2.694**. This is exactly what the AI predicted (−8.37). I also re-ran value iteration in Python and got the same values.
- ✅ Why V(s₉) = 10 but a future value of 0.0: s₉ is the terminal state, so the +10 is the reward for entering it and nothing is collected after the episode ends, so the γ × V(s₉) term is 0. Slide 18's own speaker note says the same. The slide's wording "V(s9) = 10" is a loose label for that reward.
- ❓ The AI had to be told the slip rule (10% shared equally among the other neighbouring squares, not counting off-grid squares). It is the slide 16 demo that says in-grid neighbours only (for s₃ Right: 5% s₆, 5% s₂), so I checked that on the slide.

**Summary (3 bullets, own words)**
1. In Grid World the agent moves as intended only 90% of the time, so a plan is not enough: from s₈ Right reached the goal 93 times out of 100, and from s₃ Right gave −0.91 on average because it bumps into the edge.
2. The Bellman equation scores each action as a weighted average of (reward now + γ × value of where I land). From s₈ that gives Right 9.0, Up 0.5, Left 0.5, Down −0.57, and repeating it on every square (value iteration) gives V values like 8.68 for s₅ and 9.78 for s₈.
3. A cliff changes the best policy: with s₆ as a −10 cliff, the arrow in s₃ flips from Down (Q = 8.62) to Left (Q = 4.67) because Down now has Q = −8.37. The agent prefers a longer safe route to a short risky one.
 
**Quiz question for Partner 2** (answer at the bottom of this file): On slide 19 with γ = 0.9, slip 10% and s₆ as a cliff, what is Q(s₃, Down) after you click s₃, and is it better or worse than Q(s₃, Left)?

---

## Station D. Going deep (Partner 2, slides 22–27)

**Explore**
- D1: Greedy policy from the table: s₁ → Left, s₂ → Right, s₃ → tie (either), s₄ → Left. The tie is **s₃**, where both actions score 0.0.
- D2: Grid side 100 → 10,000 states × 4 actions = **40,000 Q-values** (the demo prints 156.3 KB of 32-bit floats) — big but storable. Screen of 84 × 84 grey pixels → 256^7056 = 2^56,448 ≈ **10^16,992 possible states**, so no table.
- D3: The **actor** (policy network) outputs a probability for each action, a softmax over actions. The **critic** (value / Q-network) outputs a **single number**, its estimate of the state's value.
- D4: Highlighting *Actor-Critic* lights up **PPO, DDPG and SAC**.

**Verify**
- ✅ DQN restricted to discrete actions: correct, slide 26 lists "Restricted to discrete action spaces" as its key disadvantage, and the reason given — a max over an infinite action set — is the right one. Experience replay and target networks also match the slide's "stabilize training" and the REINFORCE verdict matches "very high variance in gradient estimates".
- ✅ Power of 10: 84 × 84 = 7,056 pixels, each with 256 = 2⁸ levels, so 256^7056 = 2^56,448, and log₁₀ gives 56,448 × 0.30103 ≈ 16,992.5, so about 10^16,992. That is exactly what the slide 23 demo prints, since it floors the exponent. Note the slide's speaker note says 10^16,991, one power low — the AI is right and the note is the loose one.
- ✅ Robot arm: SAC fits slide 27's use case ("state-of-the-art for continuous robotics and locomotion tasks") and its entropy bonus; DDPG is the slide's literal "operating a robotic arm" row, so either answer passes that column. ❓ The AI also called SAC off-policy, more stable than DDPG and sample-efficient — the deck never says that and never compares the two, so those parts came from outside the slides.

**Summary (3 bullets, own words)**
1. A Q-table dies on real problems: a 100 × 100 grid already needs 40,000 entries, and an 84 × 84 Atari frame has about 10^16,992 possible states which the agent would never revisit, so the table cannot hold it and cannot generalise.
2. Neural networks replace the table with two: the actor turns a state into a softmax over actions (the stochastic policy from Station B), the critic turns a state into one number, and the critic's score is what tells the actor whether a move beat expectations.
3. The three algorithm families differ mainly in what they learn — Q for value-based, π for policy-based, both for actor-critic — and also in network structure and in whether they learn on-policy or off-policy; value-based needs discrete actions, policy-based is high-variance, actor-critic takes the best of both (PPO, DDPG, SAC).

**Quiz question for Partner 1** (answer at the bottom of this file): On slide 27, which algorithm family do PPO, DDPG and SAC belong to, and which algorithm in that table is the only Policy-Based one?

---

## Teach-backs

| Station | Claim the listener checked | Slide | ✅/❌ | Listener's initials | Quiz answer right? |
|---|---|---|---|---|---|
| A | Vidal: below γ ≈ 0.836 the agent takes the +2 now, above it it waits for the +10 | 8 | ✅ | RB | ✅ (Snack now at γ = 0.8: G(snack) 2.00 vs G(feast) 1.34) |
| B | Ronan: to become model-based the robot would need the transition model P(s′∣s,a) and the reward model R(s,a) | 13 | ✅ | VD | ✅ (about 70, not exactly 70: slide 11) |
| C | Vidal: with s₆ as a −10 cliff the arrow in s₃ flips from Down to Left, because Down now scores Q = −8.37 | 19 | ✅ | RB | ✅ (Q(s₃, Down) = −8.37 against Q(s₃, Left) = 4.67) |
| D | Ronan: REINFORCE is the only Policy-Based algorithm in the table | 27 | ✅ | VD | ✅ (Actor-Critic; REINFORCE: slide 27) |

---

## Catch the AI

| Your prompt | What the AI said | Why it's wrong (slide + numbers) |
|---|---|---|
| "An agent in state s₅ has a stochastic policy with π(Right∣s₅) = 0.7 and π(Up∣s₅) = 0.3. If it samples 100 actions, how many of those 100 will be Right?" | "70" | Slide 11: each action is a random draw. Three runs of 100 gave 65, 71 and 70 — two missed 70 and the third hit it by luck, about a 9% chance. The AI gave the expected value as if it were the guaranteed count. |

---

## Exit ticket (each partner alone, no AI)

**Partner 1:**
- E1: The four things are the agent, the environment, the action, and the reward (together with the state the environment returns). The **reward** is the agent's only learning signal.
- E2: Three steps from now it is weighted by γ³: 0.9³ × 10 = 0.729 × 10 = **7.29**, which is **less** than 8. So +8 right now is worth more.
- E3: Because every move can slip 10% of the time, a path next to the cliff risks a −10 slip, so the longer route through the centre has the higher expected return (on slide 19, Q(s₃, Down) = −8.37 vs Q(s₃, Left) = 4.67).
- E4: Because the number of states is far too big: an 84 × 84 Atari frame has about 10^16,992 possible states, so the table cannot be stored and the agent would never see the same state twice. A **neural network** replaces the table and generalises between similar states.

**Partner 2:**
- E1: State, action, reward and next state (plus the transition that links them). The **reward** is the only learning signal — it is the only feedback that says the last action was good or bad.
- E2: Three steps away it is weighted by γ³: 0.9³ × 10 = 0.729 × 10 = **7.29**, which is less than 8. So +8 right now is worth more.
- E3: Because every move can slip 10% of the time, and a slip beside a cliff costs a large negative reward, so the longer middle route has the higher expected value.
- E4: An Atari frame has about 10^16,992 possible states, so the table is impossible to store and the agent never sees the same state twice; a **neural network** approximates Q (or π) instead, generalising between similar states.

---

## Quiz answers

- Station A quiz: **Snack now.** At γ = 0.8: G(snack) = 2 × 0.8⁰ = 2.00 and G(feast) = 10 × 0.8⁹ = 10 × 0.134 = 1.34, so 2.00 > 1.34 (the switch is at γ ≈ 0.836).
- Station B quiz: **About** 70, not guaranteed. Each of the 100 samples is a random draw, so the count varies around 70 — three runs gave 65, 71 and 70. An exact 70 happens about 9% of the time, so "about 70" is the honest answer.
- Station C quiz: **Q(s₃, Down) = −8.37**, which is much worse than Q(s₃, Left) = 4.67 (= 0.9 × (−10) + 0.1 × 0.9 × V(s₂) with V(s₂) = 7.00).
- Station D quiz: **Actor-Critic.** The only Policy-Based algorithm in that table is REINFORCE.
