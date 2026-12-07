"""Single-leg planner and controller diagnostics on shared simulator crops."""
import argparse
import csv
from pathlib import Path
import numpy as np

from ..config import BENCHMARK_EPISODE_STEPS, set_seed
from ..envs.drone_env import make_benchmark_env
from .benchmark import benchmark_map_plot_path
from .metrics import benchmark_scenario_schedule
from ..visualization.trajectories import plot_benchmark_paths
from ..baselines.rrt import RRTStarPlanner
from ..baselines.astar import AStarSmoothPlanner
from ..baselines.apf import APFPlanner
from ..baselines.orca import ORCAPlanner


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--maps',nargs='+',default=['synthetic'])
    p.add_argument('--problems',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rrt-iters',type=int,default=2200)
    p.add_argument('--max-steps',type=int,default=BENCHMARK_EPISODE_STEPS)
    p.add_argument('--out',default='stronger_baselines.csv')
    p.add_argument('--plot',default='stronger_baselines.png')
    args=p.parse_args()
    if args.problems < len(args.maps):
        p.error('--problems must allow at least one scenario per map')
    set_seed(args.seed)
    env=make_benchmark_env(args.maps,num_drones=1,max_episode_steps=args.max_steps)
    algorithms=[RRTStarPlanner(max_iterations=args.rrt_iters,seed=args.seed),AStarSmoothPlanner(),
                APFPlanner(seed=args.seed,max_steps=args.max_steps),ORCAPlanner(max_steps=args.max_steps)]
    rows=[]
    sources = tuple(env.sources)
    for i, (map_index, mission_range) in enumerate(benchmark_scenario_schedule(len(sources), args.problems)):
        env.sources = [sources[map_index]]
        env.set_mission_range(*mission_range)
        env.reset();start=env.pos[0].copy();goal=env.goal[0].copy()
        results=[alg.plan(env,start,goal) for alg in algorithms]
        for result in results[:2]:
            result.extra["static_geometric_only"] = True
        for r in results:
            rows.append({'problem':i,'map':env.geojson_path,'start_goal_distance':float(np.linalg.norm(start-goal)),
                         'mission_direct_m':float(np.linalg.norm(start-goal) + np.linalg.norm(goal-env.home[0])),
                         'algorithm':r.algorithm,'success':int(r.success),'collision_free':int(r.collision_free),
                         'path_length':r.path_length,'planning_time':r.planning_time,
                         'steps':r.steps,'final_distance':r.final_distance,**{'extra_'+k:str(v) for k,v in r.extra.items()}})
        print(f'problem {i+1}/{args.problems}: '+', '.join(f'{r.algorithm}={int(r.success)}' for r in results),flush=True)
        if i < len(sources) and args.plot:
            plot = benchmark_map_plot_path(Path(args.plot), env.geojson_path, len(sources))
            plot_benchmark_paths(env, results, str(plot))
    if rows:
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        with open(args.out,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}))
            writer.writeheader();writer.writerows(rows)
    print('\nAlgorithm           Success    Mean decision/planning time [s]')
    for alg in algorithms:
        name=type(alg).__name__;tag={'RRTStarPlanner':'RRT*','AStarSmoothPlanner':'A*+smooth','APFPlanner':'APF','ORCAPlanner':'ORCA'}[name]
        rr=[x for x in rows if x['algorithm']==tag]
        print(f'{tag:<19} {np.mean([x["success"] for x in rr]):.3f}      {np.mean([x["planning_time"] for x in rr]):.4f}')
    print('IMPORTANT: RRT*/A* are geometric plans, while APF/ORCA are dynamics-limited rollouts.')

if __name__=='__main__':main()
