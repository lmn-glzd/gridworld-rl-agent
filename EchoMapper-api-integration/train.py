import time
from api_client import GridWorldAPI
from agent import QLearningAgent

API_KEY = "9eb30e08039d911674b2"
TEAM_ID = "1446"
USER_ID = "3668"

def run_world(world_id: int,
              api: GridWorldAPI,
              agent: QLearningAgent,
              episodes: int = 6,
              max_steps: int = 800):
    qpath = f"q_tables/world_{world_id}.pkl"
    agent.load(qpath)

    # 1) enter world (only once)
    try:
        api.enter_world(world_id)
    except:
        pass
    print(f"> Entered world {world_id}")

    for ep in range(episodes):
        a = 0
        while a < 5:
            try:
                _, state = api.get_location()

                if isinstance(state, dict) and "x" in state and "y" in state:
                    s_idx = agent.state_to_idx(state)
                    break
                else:
                    print(f"[Retry] Invalid state received: {state!r}")
            except Exception as e:
                print(f"[Retry] Failed to get valid state: {e}")
            
            a += 1
            time.sleep(2)  # give the environment a moment to reset
        if a >= 5:
            agent.save(qpath)
            print(f"[Error] Failed to get valid state after 5 attempts. Exiting.")
            return
        
        total_reward = 0.0

        for step in range(max_steps):
            a = agent.choose_action(s_idx)
            move = agent.ACTIONS[a]

            try:
                reward, new_state = api.make_move(world_id, move)

                # Detect terminal state
                if new_state is None or "x" not in new_state or "y" not in new_state:
                    agent.update(s_idx, a, reward, s_idx)
                    total_reward += reward

                    if reward > 1000.0:
                        print(f"[Goal!] Reached goal with reward {reward:.2f}")
                        agent.mark_goal(s_idx)
                    else:
                        print(f"[Trap] Fell into trap. Reward: {reward:.2f}")
                        agent.mark_trap(s_idx)

                    break  # Episode ends

                s2_idx = agent.state_to_idx(new_state)
                agent.update(s_idx, a, reward, s2_idx)

                total_reward += reward
                s_idx = s2_idx

                print(f" Step {step+1}/{max_steps} | "
                      f"State: {agent.idx_to_state(s_idx)} | "
                      f"Move: {move} | Reward: {reward:.2f}")

            except Exception as e:
                print(f"[Warning] step {step+1} skipped (move={move}): {e}")

        # Save learned state after each episode
        agent.save(qpath)

        avg_eps = agent.state_eps.mean()
        print("-" * 30)
        print(f"World {world_id} | Ep {ep+1}/{episodes} | "
              f"Total Reward: {total_reward:.2f} | avg eps {avg_eps:.3f}")
        print("-" * 30)

if __name__ == "__main__":
    api = GridWorldAPI(API_KEY, TEAM_ID, USER_ID)
    agent = QLearningAgent()
    
    # qpath = "q_tables/world_2.pkl"
    # agent.load(qpath)
    # agent.mark_goal(agent.state_to_idx({"x": 17, "y": 11}))
    # agent.save(qpath)


    run_world(world_id=4, api=api, agent=agent, episodes=5)

    print("All worlds done. Final scores:")
    print(api.get_score())
