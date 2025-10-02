# main.py
import argparse
from backend.app.run import smoke_test
from backend.app.check import validate_env
from backend.app.train_overworld import train_overworld

def build_parser():
    p = argparse.ArgumentParser(description="AgentMon CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Smoke test visual aleatorio")
    pr.add_argument("--steps", type=int, default=300)
    pr.add_argument("--seed", type=int, default=123)
    pr.add_argument("--max-no-progress", type=int, default=180, dest="max_no_progress")
    pr.add_argument("--no-render", action="store_true")
    pr.set_defaults(func=lambda a: smoke_test(a.steps, a.seed, a.max_no_progress, render=not a.no_render))

    pc = sub.add_parser("check", help="Valida el entorno con SB3 check_env")
    pc.add_argument("--seed", type=int, default=123)
    pc.add_argument("--max-no-progress", type=int, default=120, dest="max_no_progress")
    pc.set_defaults(func=lambda a: validate_env(a.seed, a.max_no_progress))

    pt = sub.add_parser("train", help="Entrenamiento baseline Overworld")
    pt.add_argument("--steps", type=int, default=10_000)
    pt.add_argument("--seed", type=int, default=123)
    pt.add_argument("--device", type=str, default="cpu")
    pt.add_argument("--max-no-progress", type=int, default=180, dest="max_no_progress")
    pt.add_argument("--replay-capacity", type=int, default=50_000, dest="replay_capacity")
    pt.add_argument("--batch-size", type=int, default=64, dest="batch_size")
    pt.add_argument("--gamma", type=float, default=0.99)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--eps-start", type=float, default=1.0, dest="eps_start")
    pt.add_argument("--eps-end", type=float, default=0.05, dest="eps_end")
    pt.add_argument("--eps-decay", type=int, default=10_000, dest="eps_decay")
    pt.add_argument("--target-update", type=int, default=1000, dest="target_update")
    pt.add_argument("--use-rnd", action="store_true", dest="use_rnd")
    pt.add_argument("--alpha", type=float, default=0.1)
    pt.add_argument("--rnd-update-every", type=int, default=4, dest="rnd_update_every")
    pt.add_argument("--log-interval", type=float, default=5.0, dest="log_interval")
    pt.set_defaults(func=lambda a: train_overworld(
        steps=a.steps, seed=a.seed, device=a.device, max_no_progress=a.max_no_progress,
        replay_capacity=a.replay_capacity, batch_size=a.batch_size,
        gamma=a.gamma, lr=a.lr, eps_start=a.eps_start, eps_end=a.eps_end,
        eps_decay=a.eps_decay, target_update=a.target_update, use_rnd=a.use_rnd,
        alpha=a.alpha, rnd_update_every=a.rnd_update_every, log_interval=a.log_interval
    ))
    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()