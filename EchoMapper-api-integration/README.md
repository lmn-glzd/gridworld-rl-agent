
## **1. Learning Rate (α)**

- **Definition**:  
    Controls how much newly acquired information overrides old information.
    
- **Implementation**:
    - `alpha` (α) is set in the agent during initialization.
    - Default value: **0.1**.
    - Used in the **Q-value update rule**:$$Q(s,a) \leftarrow Q(s,a) + \alpha \times \text{TD Error}$$        where 
$$\text{TD Error} = \gamma \times \max_{a'} Q(s',a') - Q(s,a)$$
- **Best Practices**:
    
    - Small α → Slow learning but stable.
        
    - Large α → Fast learning but risk of instability.
        

**Code Reference**:

```python
self.alpha = alpha
self.Q[s_idx, action] += self.alpha * td_error
```

【Source: agent.py】

---

## **2. Exploration Rate / Exploration Mechanism (ε)**

- **Purpose**:  
    Balance between **exploration** (trying new actions) and **exploitation** (using known good actions).
    
- **Implementation**:
    
    - Starts with high **exploration rate** `eps_start = 1.0`.
        
    - Decreases over time by a decay factor `eps_decay = 0.995` down to `eps_min = 0.05`.
        
    - **Per-State Epsilon**:  
        Each **state** has its **own epsilon**, allowing fine-grained control.
        
- **Exploration Strategy**:
    
    - Prefer **safe moves** (avoiding traps).
        
    - If no safe move available → pick random action.
        
    - Otherwise, exploit knowledge (greedy or goal-chasing).
        

**Code Reference**:

```python
if random.random() < eps:
    # Explore: safe move if possible
else:
    # Exploit: greedy or goal-biased move
```

【Source: agent.py】

---

## **3. State Saving**

- **Purpose**:
    
    - Save learning progress.
        
    - Avoid losing Q-table and exploration rates between runs.
        
    - Enable long-term training across sessions.
        
- **Saved Data**:
    
    - Q-table (`self.Q`).
        
    - State-wise exploration rates (`self.state_eps`).
        
    - Trap positions.
        
    - Goal position.
        
- **When Saving Happens**:
    
    - After every episode.
        
    - After critical failures (e.g., invalid state received 5 times).
        

**Code Reference**:

```python
agent.save(qpath)
```

**Details**:

```python
pickle.dump({
    "Q": self.Q,
    "state_eps": self.state_eps,
    "trap_positions": list(self.trap_positions),
    "goal_position": self.goal_position
}, f)
```

【Source: agent.py, train.py】

---

## **4. Learning Features**

### a) **Per-State Exploration Decay**

Each state’s exploration rate decays independently based on visit frequency.

```python
self._decay_state_epsilon(s_idx)
```

---

### b) **Trap Avoidance**

- Agent **remembers trap locations**.
    
- Traps are avoided both during exploration and exploitation.
    

```python
self.trap_positions.add((state["y"], state["x"]))
```

【Source: agent.py】

---

### d) **Robust API Interactions**

- **Retries** upon API failure (GET/POST).
    
- **Retries** to fetch valid states (up to 5 attempts).
    

```python
if a >= 5:
    agent.save(qpath)
    print(f"[Error] Failed to get valid state after 5 attempts. Exiting.")
```

【Source: api_client.py, train.py】

---

# **Summary Table**

|Topic|Key Point|
|---|---|
|Learning Rate (α)|Controls Q-table update magnitude|
|Exploration Rate (ε)|Per-state, decays after visits|
|State Saving|Save Q-table, epsilon, traps, goal|
|Learning Features|Safe exploration, trap avoidance, goal bias, API robustness|