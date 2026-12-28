---
title: "Fear-EBDI: model description (ODD protocol)"
author: "Ahmed Dridi, Sci-Society Lab"
---

This document follows the ODD (Overview, Design concepts, Details) protocol for describing individual- and agent-based models, as updated by Grimm et al. (2020). It describes the model as implemented in version 1.0.1 of the code. Its aim is to let a reader rebuild the model without reading the source.

# 1. Purpose and patterns

**Purpose.** The model asks whether a formal account of fear helps software agents balance two goals that conflict: rescuing victims from a spreading fire, and surviving. It compares a team whose decisions are regulated by fear with teams that use no fear or simpler rules. It also examines what happens when fear spreads between teammates.

The model is a theoretical test bed for agent design. It is not a prediction of how people behave in a real fire.

**Patterns.** The model is judged by whether it shows the following patterns, which correspond to hypotheses H1 to H4 in Dridi (2026):

1. *Balanced and stable self-preservation (H1).* Agents with no fear rescue victims but often die, and agents that retreat at any sign of danger survive but rescue few. Fear should improve survival without a large loss of rescues. A retreating agent should not switch rapidly between retreating and advancing.
2. *Two separate effects of coping (H2).* Weakening fear when the agent can cope should shorten retreats. Fighting the fire should preserve health and survival.
3. *Intermediate optimum (H3).* Combined performance should be best at intermediate sensitivity to fear, and worse at very low or very high sensitivity.
4. *Early warning (H4).* Moderate contagion should make Responders vigilant sooner and improve survival. Strong contagion should cause more collective retreats.

# 2. Entities, state variables and scales

The entities are grid cells, victims, and agents of two roles: Scouts and Responders.

**Cells**

| Variable | Type | Meaning |
|---|---|---|
| type | fixed | free, obstacle or base |
| hazard $h$ | real, 0 to 1 | fire intensity; 0 means not burning |

**Victims**

| Variable | Type | Meaning |
|---|---|---|
| position | cell | moves with the carrier when carried |
| timer | real, ticks | time left to live |
| status | category | waiting, carried, rescued or perished |

**Agents: physical state**

| Variable | Type | Meaning |
|---|---|---|
| role | fixed | Scout or Responder (Table 2 in Section 7) |
| position | cell | |
| health | real | 0 means dead |
| charges | integer | fire-suppression charges left |
| carried victim | id or none | at most one |

**Agents: internal state**

| Variable | Type | Meaning |
|---|---|---|
| hazard belief $p(v)$ | real, 0 to 1, per cell | believed probability that cell $v$ is burning |
| intensity belief $\hat h(v)$ | real, 0 to 1, per cell | believed intensity if burning |
| visited | yes/no, per cell | whether the cell has been seen |
| known victims | list | position, timer and time of last report |
| fear $F$ | real, 0 to 1 | |
| mode | category | CALM, VIGILANT or SELF_PRESERVE |
| intention and path | category, list of cells | current plan |

The team in most experiments has three Scouts (ids 0 to 2) and three Responders (ids 3 to 5).

**Scales.** The grid has 25 × 25 cells and does not wrap around. Neighbors are the four cells above, below, left and right. Time advances in ticks. An episode lasts at most 180 ticks. Cells and ticks are abstract units and are not calibrated to meters or seconds.

# 3. Process overview and scheduling

Each tick runs these steps in order:

1. **Sense, communicate and decide.** Agents are processed in order of id. Each living agent:
    - observes the cells and victims in its vision radius;
    - updates its beliefs, first with the predicted spread of the fire, then with its observation, then with messages that teammates now in range sent on the previous tick;
    - appraises the situation, updates its fear and sets its mode;
    - keeps its current plan or chooses a new intention;
    - outputs one action and one message.
2. **Act.** The environment carries out all actions in order of id.
3. **Fire.** Fire spreads, grows and is suppressed.
4. **Damage.** Living agents are burned by the cells they crossed this tick.
5. **Victims.** Victims' timers count down.

The world does not change during step 1, so an agent's id gives it no advantage in sensing. Messages take one tick to arrive. An episode ends after 180 ticks, or earlier if every agent is dead or no victim is waiting or being carried.

# 4. Design concepts

**Basic principles.** The agents follow the Belief–Desire–Intention (BDI) architecture. Fear is modeled as a prospect-based emotion in the sense of Ortony, Clore and Collins (1988): it responds to the likelihood and the undesirability of an event that has not happened yet. Following Lazarus (1991), a threat causes less fear when the agent has the means to cope with it. Fear changes how an agent weighs risk and which intentions it adopts. It never changes the stored beliefs.

**Emergence.** Rescue rates, survival, episodes of collective retreat and early warning emerge from the interaction of fire, sensing and individual decisions. The mode thresholds and the order of intentions are imposed.

**Adaptation.** Agents adapt their path, intention and use of suppression to their beliefs, fear and mode.

**Objectives.** When choosing a victim, an agent maximizes a score that rises with path survival and falls with the victim's remaining time and the distance. When planning a path, it minimizes length plus risk, and the weight on risk grows with fear.

**Learning.** Agents do not change their decision rules during or between episodes.

**Prediction.** Agents predict one tick of fire spread from their beliefs. They also estimate damage along the next six steps of their plan and the chance of getting back to the base.

**Sensing.** Agents know the layout of obstacles and the base from the start. They see fire in their vision radius with errors: a burning cell is missed with probability 0.05, and a cell that is not burning is reported as burning with probability 0.05. They see victims in the radius without error, including the exact timer. Obstacles do not block sight. Agents know their own health and charges exactly.

**Interaction.** Agents within nine cells of each other exchange messages containing position, fear, fire reports, known and resolved victims, the victim they have claimed, and victims they want to hand off. If contagion is on, a teammate's higher fear raises the agent's own. Agents do not block each other, so several can share a cell. They also interact indirectly by suppressing fire and removing victims.

**Stochasticity.** Randomness is used for the obstacle layout, the positions and timers of victims, the first fires, sensor errors, and the ignition of cells. Agents' decisions are deterministic. One random number generator, set by the episode's seed, supplies every draw. Two variants run with the same seed therefore start from the same map, victims and fires. Later draws can differ, because the number of sensor readings depends on where the agents are.

**Collectives.** There are none beyond the team, which is fixed. Coordination comes only from claims and hand-offs.

**Observation.** Each episode records the rescue rate (rescued victims divided by all victims), the survival rate (living agents divided by all agents), the harmonic mean of the two (F1), mean remaining health, ticks spent in each mode, switches into and out of SELF_PRESERVE, retreats shorter than six ticks, suppressions, hand-offs and mean fear. Experiment 2 also records when alarms pass from Scouts to Responders.

# 5. Initialization

1. The base is the 2 × 2 block of cells in the corner at row 0, column 0.
2. Every cell outside the 3 × 3 block at that corner becomes an obstacle with probability 0.14. Free cells that cannot be reached from the base are then turned into obstacles.
3. Ten victims are placed on different free cells chosen at random, at least 7 steps (Manhattan distance) from the corner. Each timer is drawn uniformly between 65 and 125 ticks.
4. Six fires with intensity 0.35 start on different free cells chosen at random, at least 6 steps from the corner and not on a victim.
5. Agents start in the base with full health and charges. Agent $i$ takes base cell $i \bmod 4$.
6. Each agent starts with $F = 0$ and mode CALM. For every free cell, $p = 0.01$ and $\hat h = 0.35$. For obstacles and the base, both are 0.

Initial conditions differ only through the seed. Experiments use seeds 0 to 59, 0 to 49 or 0 to 24.

# 6. Input data

The model uses no input data to represent processes that change over time.

# 7. Submodels

## 7.1 Fire

A free cell that is not burning ignites with probability

$$P_{\text{ign}}(v) = 1 - \prod_{u \in N(v)} \bigl(1 - p_{sp}\, h(u)\bigr),$$

where $N(v)$ are its four neighbors. A newly ignited cell has intensity $h_{\text{init}}$. A burning cell grows as

$$h \leftarrow h + g\, h\,(1 - h).$$

Each suppression aimed at a burning cell then subtracts the agent's suppression power from $h$, down to a minimum of 0. A cell whose fire has been put out can ignite again. Obstacles and the base never burn.

## 7.2 Actions

- **Move:** follow the path for up to $s$ cells, where $s$ is the agent's speed.
- **Suppress:** use one charge on the agent's own cell or a neighboring cell.
- **Pick up:** take one waiting victim on the same cell, if not already carrying one.
- **Drop:** deliver the carried victim if in the base. The victim is then rescued.
- **Wait:** do nothing.

## 7.3 Damage and victims

After the fire update, an agent that crossed $n$ cells loses health for each of them:

$$\text{loss} = \frac{1}{n}\,(1 - \rho)\, D\, h(v),$$

where $\rho$ is its armor and $D$ the base damage. An agent that stays in place counts as $n = 1$. At zero health the agent dies, and a victim it was carrying is left waiting on that cell.

The timer of each waiting or carried victim falls by $1 + \mu\, h(v)$ per tick. At zero the victim perishes.

## 7.4 Beliefs

**Prediction.** Each agent applies the ignition formula of Section 7.1 to its beliefs, with $p(u)\,\hat h(u)$ in place of $h(u)$. Only neighbors with $p(u) > 0.15$ count. With the resulting ignition probability $P$, the belief becomes $1 - (1 - p)(1 - P)$.

**Observation.** For each cell in view, the log-odds of $p$ change by $\ln\frac{1 - \varepsilon_{fn}}{\varepsilon_{fp}}$ if fire is reported and by $\ln\frac{\varepsilon_{fn}}{1 - \varepsilon_{fp}}$ if not. The result is limited to between −14 and 14. If fire is reported, $\hat h$ becomes the observed intensity, or 0.35 for a false alarm. If not, $\hat h$ is halved, down to a minimum of 0.05.

**Messages.** An agent reports the cells it has just observed if $p \geq 0.30$ or $p \leq 0.05$. The receiver adopts a report if it is more recent than its own last information on that cell. Victim reports work the same way. A known victim is marked as resolved when its cell is in view and the victim is not there, or when the agent picks it up. Resolved victims are shared too, so that teammates stop looking for them. A resolved victim that is seen again, for example after its carrier has died, becomes known again.

## 7.5 Perceived risk

Fear makes dangers look more likely when the agent appraises and plans:

$$\tilde p(v) = p(v)^{\gamma}, \qquad \gamma = e^{-\zeta F}.$$

The stored belief $p(v)$ is unchanged.

## 7.6 Threat appraisal

The agent appraises three prospects, using its fear from the previous tick to compute $\tilde p$.

**Being injured.** Let $H$ be its current health, and $\mathcal{P}$ its own cell plus the next $K$ cells of its plan:

$$\hat d = \frac{(1-\rho)\,D}{H} \sum_{v \in \mathcal{P}} \tilde p(v)\, \hat h(v), \qquad a_{\text{self}} = w_{\text{surv}} \bigl(1 - e^{-\nu \hat d}\bigr).$$

**Being trapped.** Let $S_{\text{esc}}$ be the survival probability of the best path to the base (Section 7.10, with $\beta = \beta_{\max}$), or 0 if there is no path:

$$a_{\text{trap}} = w_{\text{trap}}\,(1 - S_{\text{esc}}).$$

**Losing a victim.** For each known victim, let $t_{\text{arr}}$ be the Manhattan distance divided by the agent's speed, and $t_{\text{rem}}$ the time the victim is thought to have left:

$$a_{\text{vic}} = \max_{\text{victims}} \frac{w_{\text{vic}}}{1 + e^{-s_{\text{vic}} (t_{\text{arr}} - t_{\text{rem}})}}.$$

## 7.7 Coping

Coping potential combines suppression charges $U$, resilience and the chance of escape:

$$c_{\text{self}} = c_{\text{trap}} = \omega_1 \frac{U}{U_{\max}} + \omega_2\, \rho\, \frac{H}{H_{\max}} + \omega_3\, S_{\text{esc}} \frac{s}{2}.$$

The first term is 0 for agents without charges. $c_{\text{vic}}$ is the same without the first term. The 2 is the speed of the fastest role. The stimulus is the largest threat after coping, limited to between 0 and 1:

$$E = \max_{k \in \{\text{self, trap, vic}\}} a_k\,(1 - \eta\, c_k).$$

## 7.8 Fear dynamics and contagion

$$F_i \leftarrow F_i + \Delta t \bigl[-\lambda F_i + (1 - F_i)(\alpha E_i + \kappa\, C_i)\bigr].$$

Contagion counts only teammates whose reported fear is higher than the agent's own:

$$C_i = \sum_{j:\, F_j > F_i} \frac{w_{ij}}{\max\bigl(1, \sum_k w_{ik}\bigr)}\,(F_j - F_i), \qquad w_{ij} = e^{-d_{ij}/d_0},$$

where the sum over $k$ runs over the same teammates and $d_{ij}$ is the straight-line distance to the position in the message. The code rejects parameters that break $\Delta t\,(\lambda + \alpha + \kappa) \leq 1$. Under this condition fear always stays between 0 and 1.

## 7.9 Modes

| Condition, checked in this order | Mode |
|------------|------|
| $F \geq \theta_{\text{abort}}$ | SELF_PRESERVE |
| mode was SELF_PRESERVE and $F > \theta_{\text{recover}}$ | SELF_PRESERVE |
| $F \geq \theta_{\text{alert}}$ | VIGILANT |
| otherwise | CALM |

The gap between $\theta_{\text{abort}}$ and $\theta_{\text{recover}}$ prevents rapid switching. With the default parameters, an agent that enters SELF_PRESERVE stays there for at least 6 ticks. An agent that leaves it with $F \geq \theta_{\text{alert}}$ becomes VIGILANT.

## 7.10 Path planning

Paths are found with the A* algorithm. Entering cell $v$ costs

$$1 + \beta\,(1 - \rho)\bigl[-\ln(1 - \tilde p(v))\bigr], \qquad \beta = \beta_0 + \beta_{\max} \frac{F^{m}}{F^{m} + \theta_{\text{alert}}^{m}}.$$

The heuristic is the Manhattan distance to the nearest goal. $\tilde p$ is capped at 0.9999. The survival probability of a path is the product of $1 - \tilde p(v)$ over its cells, excluding the first.

## 7.11 Choosing an intention

An agent keeps its plan unless one of these holds:

- its path is used up, or one of the cells it would enter this tick has $p \geq \theta_{\text{haz}}$;
- its mode changed;
- its fear rose by more than $\delta_{\text{shock}}$ in one tick;
- it is carrying a victim but not heading home;
- it is standing on a waiting victim;
- it is exploring and knows of a victim;
- the victim it claimed is no longer known.

It then takes the first option that applies:

1. **Drop** a carried victim, if in the base.
2. **Retreat** to the base, if in SELF_PRESERVE, with $\beta$ of at least $\beta_{\max}$. Wait there if already in the base.
3. **Carry** a victim to the base.
4. **Pick up** a victim on the same cell.
5. **Suppress** fire, if VIGILANT, with charges left and $c_{\text{self}} \geq \theta_{\text{cope}}$. The target is the cell with the largest $\tilde p\,\hat h$ among its own and the four neighboring cells with $\tilde p \geq \theta_{\text{haz}}$.
6. **Rescue** a known victim. Victims claimed by a teammate with a lower id are skipped. A VIGILANT agent with no charges also skips victims whose path survival is below $s_{\min}$, and asks teammates to take them over (hand-off). The agent picks the victim with the highest score, defined below.
7. **Explore** toward the unseen free cell with the smallest distance to the agent plus 0.25 times the distance to an anchor cell. The anchor for agent $i$ is row $7i \bmod 25$, column $11i \bmod 25$, so that teammates spread out.
8. **Wait**.

The score used in step 6 is

$$\text{score} = \frac{\text{path survival}}{\max(1,\ \text{timer} + \text{number of cells in the path})}.$$

The timer is the last reported value, and the number of cells includes the starting cell. An agent with charges multiplies the score by 1.5 for victims that were handed off.

## 7.12 Variants compared

| Variant | Difference from the full model |
|-------|--------------------|
| Rational-BDI | $F = 0$ and CALM at all times, so $\beta = \beta_0$. No suppression or hand-offs. It also does not check whether the next cells look dangerous, so it replans less often than the other variants. This makes it different from the full model with $\alpha = 0$ (Experiment 1C), which does make that check. |
| Rule-Threshold | $F = 1$ and SELF_PRESERVE when any cell in view has $p \geq \theta_{\text{rule}}$; otherwise $F = 0$ and CALM. |
| Adaptive-Rule | Uses the same appraisal but no memory: $F = E$, and $\tilde p = p$. SELF_PRESERVE if health is below 35%, $S_{\text{esc}} < 0.45$ or $E \geq \theta_{\text{abort}}$. Otherwise VIGILANT if health is below 70%, $S_{\text{esc}} < 0.75$ or $E \geq \theta_{\text{alert}}$. Otherwise CALM. $\beta$ is $\beta_{\max}$, $\beta_0 + \beta_{\max}/2$ or $\beta_0$ in these three modes. |
| Fear-EBDI (No Coping) | $\eta = 0$, no suppression, no extra weight for handed-off victims. When VIGILANT, hands off every victim whose path survival is below $s_{\min}$, even with charges left. |
| Full Fear-EBDI | None. |

## 7.13 Parameters

**Table 1. Environment**

| Symbol | Name in code | Value |
|---|---|---|
| | `width`, `height` | 25, 25 |
| | `obstacle_density` | 0.14 |
| | `num_initial_fires` | 6 |
| | `num_victims` | 10 |
| | `max_steps` | 180 |
| $p_{sp}$ | `p_spread` | 0.08 |
| $h_{\text{init}}$ | `h_init` | 0.35 |
| $g$ | `growth_rate` | 0.10 |
| $D$ | `dmg_rate` | 40 |
| | `victim_timer_min`, `victim_timer_max` | 65, 125 |
| $\mu$ | `mu_victim` | 3.0 |
| $\varepsilon_{fp}$, $\varepsilon_{fn}$ | `eps_fp`, `eps_fn` | 0.05, 0.05 |
| | `r_comm` | 9 |

**Table 2. Roles**

| Symbol | Name in code | Scout | Responder |
|---|---|---|---|
| $s$ | `speed` | 2 | 1 |
| | `r_vis` | 6 | 4 |
| $H_{\max}$ | `h_max` | 65 | 130 |
| $U_{\max}$ | `u_max` | 0 | 8 |
| $\rho$ | `armor` | 0.05 | 0.60 |
| | `suppression_power` | 0 | 0.65 |

**Table 3. Fear, coping and planning**

| Symbol | Name in code | Value |
|---|---|---|
| $\Delta t$ | `dt` | 0.5 |
| $\lambda$ | `lam` | 0.15 |
| $\alpha$ | `alpha` | 0.70 |
| $\kappa$ | `kappa` | 0 |
| $\eta$ | `eta` | 0.75 |
| $\zeta$ | `zeta` | 0.45 |
| $\theta_{\text{alert}}$, $\theta_{\text{recover}}$, $\theta_{\text{abort}}$ | `theta_alert`, `theta_recover`, `theta_abort` | 0.25, 0.40, 0.62 |
| $\theta_{\text{cope}}$, $\theta_{\text{haz}}$, $\theta_{\text{rule}}$ | `theta_cope`, `theta_haz`, `theta_rule` | 0.45, 0.25, 0.35 |
| $\beta_0$, $\beta_{\max}$, $m$ | `beta_0`, `beta_max`, `hill_p` | 0.5, 18, 3 |
| $K$, $\nu$ | `horizon_k`, `nu_dmg` | 6, 3.0 |
| $w_{\text{surv}}$, $w_{\text{trap}}$, $w_{\text{vic}}$ | `w_surv`, `w_trap`, `w_vic` | 1.0, 0.80, 0.35 |
| $s_{\text{vic}}$ | `s_vic` | 0.10 |
| $\omega_1$, $\omega_2$, $\omega_3$ | `omega_1`, `omega_2`, `omega_3` | 0.45, 0.35, 0.20 |
| $\delta_{\text{shock}}$ | `delta_shock` | 0.18 |
| $s_{\min}$ | `s_min` | 0.35 |
| $d_0$ | `d0_comm` | 7 |

**Choice of values.** The step $\Delta t$ limits the strength of contagion: with $\Delta t = 0.5$, $\lambda = 0.15$ and $\alpha = 0.55$, the condition in Section 7.8 allows $\kappa$ up to 1.30, which is the largest value tested. Experiment 1C varies $\alpha$ and $\lambda$, and Experiment 2 varies $\kappa$. The value $\kappa = 0.75$ was singled out after the sweep because it performed best, so comparisons based on it are exploratory.

## 7.14 Simulation experiments

| Experiment | What varies | Seeds | Episodes |
|------|------------------------|---|---|
| 1A | five variants, six-agent team | 60 | 300 |
| 1B | five variants, one Responder alone | 60 | 300 |
| 1C | $\alpha$ in {0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.75} × $\lambda$ in {0.05, 0.10, 0.15, 0.25} | 25 | 700 |
| 1D | $\eta$ in {0, 0.75} × suppression off or on; hand-off weight always on | 60 | 240 |
| 2 | no communication, or $\kappa$ from 0 to 1.20 in steps of 0.15 and 1.30; $\alpha = 0.55$ | 50 | 550 |

Other parameters keep the values in Tables 1 to 3. The total is 2,090 episodes.

# References

Grimm, V., Railsback, S. F., Vincenot, C. E., et al. (2020). The ODD protocol for describing agent-based and other simulation models: A second update to improve clarity, replication, and structural realism. *Journal of Artificial Societies and Social Simulation*, 23(2), 7. https://doi.org/10.18564/jasss.4259

Lazarus, R. S. (1991). *Emotion and Adaptation*. Oxford University Press.

Ortony, A., Clore, G. L., and Collins, A. (1988). *The Cognitive Structure of Emotions*. Cambridge University Press.

Dridi, A. (2026). *A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue*. Zenodo. https://doi.org/10.5281/zenodo.25494462
