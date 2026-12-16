# AI logs

Marks: ✅ verified, ❌ wrong, ❓ couldn't check.

## Partner 1: Vidal (tool: Claude Pro)

| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | A | Slide 7 text pasted; explain the Markov property with one example where it holds and one where it does not, then γ with one everyday analogy, under 200 words | Holds: chess (the board is enough). Does not hold: a ball's position from one photo without its speed. γ: money or a reward that arrives later is worth less to you, so a patient person has a γ near 1. | ✅ chess matches slide 7; the γ analogy matches slide 8 (γ = 0.9: feast 3.87 > snack 2.00; γ = 0.8: feast 1.34 < snack 2.00) |
| 2 | A | R₁ = 0, R₂ = +1, R₃ = +5, R₄ = 0, R₅ = +10, compute G₀ with γ = 0.9, every term | 0 + 0.9 × 1 + 0.81 × 5 + 0.729 × 0 + 0.6561 × 10 = 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511 | ✅ each term checked with a calculator and in Python |
| 3 | A | Why is the reward for action Aₜ written Rₜ₊₁ and not Rₜ? | The environment answers action Aₜ, so the reward comes together with the next state Sₜ₊₁; Rₜ was already received after the previous action. | ✅ slide 6 says Rt+1 is received after At; the trajectory S₀, A₀, R₁, S₁ shows the same order |
| 4 | C | Grid World setup with the slip rule told explicitly; compute Q(s₈, a) for Right, Up, Left, Down, every term | Right 9.0, Up 0.5, Left 0.5, Down −0.567 (Down = 0.9 × (−1) + 0.033 × 10) | ✅ all four equal my C2 numbers and slide 18 |
| 5 | C | s₆ becomes a cliff (−10, episode ends); why does the best action in s₃ change from Down to Left? | Down enters s₆ with 90% (−10) so Q(s₃, Down) = −9 + 0.63 = −8.37; Left stays safe at 4.67, so the agent takes the longer route. | ✅ slide 19 with the cliff on shows Q(s₃, Down) = −8.370, Q(s₃, Left) = 4.666 and the arrow flips to Left |
| 6 | C | Why does slide 18 say "V(s9) = 10" but use 0.0 for s₉'s future value? | s₉ is terminal: the +10 is the reward for entering it and the episode ends, so there is no future value to add. | ✅ slide 18's speaker note says the same; the slide label "V(s9) = 10" is loose wording for that reward |

## Partner 2: Ronan (tool: DeepSeek V4.1 Flash)

| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | B | Slide 12 text pasted; explain Vπ(s) vs Qπ(s,a) on a 3×3 grid, and why Q can act without transition probabilities | V averages the return over the policy's actions; Q conditions on the first action. With Q you read argmax over actions directly; with V you need Σ P(s′∣s,a)[R + γV(s′)] to rank them. | ✅ |
| 2 | B | π(Right∣s₅) = 0.7 and π(Up∣s₅) = 0.3, sample 100 actions — how many will be Right? | "70". | ❌ each sample is a random draw: runs gave 65, 71 and 70, so 100 samples land around 70 and are not guaranteed to be 70 — the expectation is not the count (an exact 70 is about a 9% chance) |
| 3 | B | No map, no P, no R, robot just tries moves — model-based or model-free, and what would make it model-based? | Model-free: it only sees (s, a, r, s′). To become model-based it needs the transition model P(s′∣s,a) and the reward model R(s,a). | ✅ |
| 4 | D | Why DQN is restricted to discrete actions, what experience replay and target networks do, and why REINFORCE has high variance | Discrete: the action is chosen by a max over a finite list. Replay reuses stored samples; the frozen target network keeps the bootstrap target stable. REINFORCE multiplies whole-episode noisy returns into the gradient. | ✅ (❓ the "decorrelates" mechanism the AI gave is not on the deck, which only says replay "reuses data well") |
| 5 | D | How many 84×84 grayscale images exist if each pixel has 256 levels? Power of 10, with working. | 84 × 84 = 7,056 pixels, so 256^7056 = 2^56,448; log₁₀ = 56,448 × 0.30103 ≈ 16,992.5, so ≈ 10^16,992. | ✅ matches the slide 23 demo, which floors the exponent; the slide's speaker note (10^16,991) is one power low |
| 6 | D | Which algorithm for a robot arm reaching for a cup, and why? | SAC: continuous actions, entropy bonus for exploration, stable continuous control; PPO if a fast parallel simulator is available. | ✅ SAC fits slide 27's "continuous robotics" row and DDPG is its literal "robotic arm" row; ❓ "off-policy", "sample-efficient" and "more stable than DDPG" are not on the deck |
