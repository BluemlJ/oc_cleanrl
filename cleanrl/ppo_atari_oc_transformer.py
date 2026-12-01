# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_ataripy
import os
import sys
import tyro
import time
import random
import warnings

import numpy as np

from tqdm import tqdm
from rtpt import RTPT
from pathlib import Path
from dataclasses import dataclass

from typing import Literal

import gymnasium as gym
from gymnasium import logger

# Set CUDA environment variable for determinism
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder
import torch.optim as optim

from torch.distributions.categorical import Categorical

from stable_baselines3.common.atari_wrappers import (  # isort:skip
    EpisodicLifeEnv,
    FireResetEnv,
    NoopResetEnv,
)
from stable_baselines3.common.vec_env import VecNormalize, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed

oc_atari_dir = os.getenv("OC_ATARI_DIR")

if oc_atari_dir is not None:
    a = os.path.join(os.path.dirname(os.path.abspath(__file__)), oc_atari_dir)
    sys.path.insert(1, a)

# Add the evaluation directory to the Python path to import custom evaluation functions
eval_dir = os.path.join(Path(__file__).parent.parent, "cleanrl_utils/evals/")
sys.path.insert(1, eval_dir)
from generic_eval import evaluate  # noqa

from cleanrl.architectures.common import layer_init

from ocrltransformer.wrappers import EgoCentricWrapper as OCWrapper
from ocrltransformer.wrappers import LandmarkWrapper

import ocatari_wrappers


warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class Args:
    # General
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = np.random.randint(np.iinfo(int).max)
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    # Environment
    env_id: str = "ALE/Pong-v5"
    """the id of the environment"""
    obs_mode: str = "ori"
    """observation mode for OCAtari"""
    backend: int = 0
    """Which Backend should we use: 0 - OCATARI, 1 - OCALLM, 2 - HACKATARI"""
    modifs: str = ""
    """Modifications for Hackatari"""
    new_rf: str = ""
    """Path to a new reward functions for OCALM and HACKATARI"""
    frameskip: int = 4
    """the frame skipping option of the environment"""

    # Tracking
    track: bool = True
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "OCRL_Transformer"
    """the wandb's project name"""
    wandb_entity: str = "AIML_OC"
    """the entity (team) of wandb's project"""
    wandb_dir: str = "./wandb"
    """the wandb directory"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    ckpt: str = ""
    """Path to a checkpoint to a model to start training from"""
    logging_level: int = 40
    """Logging level for the Gymnasium logger"""
    author : str = "CD"
    """Initials of the author"""

    # Algorithm specific arguments
    total_timesteps: int = 10_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 10
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # Transformer
    emb_dim: int = 128
    """input embedding size of the transformer"""
    num_heads: int = 8
    """number of multi-attention heads"""
    num_blocks: int = 3
    """number of transformer blocks"""
    pooling_type: str = "mean"
    """the type of the pooling layer"""
    num_post_layers: int = 0
    """number of [Linear, ReLU] layers after pooling, before the actor/critic heads"""
    masking: bool = True
    """masking away padding objects for batching purpose"""
    dropout: float = 0.0
    """dropout probability in the transformer layers"""
    encoder_dims: tuple[int, ...] = ()
    """layer dimensions of the encoder layers"""

    # Wrapper
    player_name: str = ""
    """the name of the player category"""
    use_polar_coordinates: bool = False
    """use egocentric polar coordinates instead of cartesian coordinates"""
    relative_velocity: bool = True
    """use relative velocity as well"""
    type_embedding: Literal[None, "additive", "one_hot"] = "one_hot"
    """how the type is embedded into the object vector"""
    include_wh: bool = False
    """use width and height of the objects in addition to position and velocity"""
    zero_player: bool = False
    """Player position always zero to have no absolute values"""
    normalize_objects: bool = False
    """Normalize position and velocity to [0, 1]"""

    # Ablation
    landmarks: tuple[tuple[int, int], ...] = ()
    offset: tuple[int, int] = (0, 0)
    exclude: tuple[str, ...] = ()

    # Imperfect detection
    detection_failure_probability: float = 0.0
    """probability that an object is not detected"""
    mislabeling_probability: float = 0.0
    """probability that an object is labeled incorrectly"""
    noise_std: float = 0.0
    """noise added to position and dimensions of objects"""
    noise_tracked_velocity: bool = True
    """keep the velocities behind the noise wrapper (TrackedImperfectDetectionWrapper); --no-noise-tracked-velocity uses
    the old ImperfectDetectionWrapper, which sets all velocities to zero (runs before this field existed)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, idx, capture_video, run_dir):
    def thunk():
        logger.set_level(args.logging_level)
        if args.backend == 2:
            logger.info("Using Hackatari backend")
            from hackatari.core import HackAtari  # noqa: F401
            env = HackAtari(env_id, modifs=args.modifs.split(" "),
                            rewardfunc_path=args.new_rf, mode="ram",
                            hud=False, render_mode="rgb_array", logger=logger,
                            render_oc_overlay=False, frameskip=args.frameskip)
        elif args.backend == 1:
            logger.info("Using RLLM backend")
            from OC_RLLM.ocallm.core import RLLMEnv  # noqa: F401
            from OC_RLLM.get_reward_function import get_reward_function as grf  # noqa: F401
            env = RLLMEnv(env_id, "ram", grf(env_id), hud=False,
                          render_mode="rgb_array", render_oc_overlay=False)
        elif args.backend == 0:
            logger.info("Using OCAtari backend")
            from ocatari.core import OCAtari
            env = OCAtari(
                env_id, mode="ram", hud=False, render_mode="rgb_array",
                render_oc_overlay=False, obs_mode=args.obs_mode
            )
        else:
            raise ValueError("Unknown Backend")

        if capture_video and idx == 0:
            env = gym.wrappers.RecordVideo(env,
                                           f"{run_dir}/media/videos",
                                           disable_logger=True)

        if len(args.landmarks) > 0:
            env = LandmarkWrapper(env, args.landmarks)

        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = NoopResetEnv(env, noop_max=30)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)

        # Imperfect detection wrappers (optional)
        if (args.detection_failure_probability > 0
                or args.mislabeling_probability > 0
                or args.noise_std > 0):
            # velocities from consecutive noisy detections (the old ImperfectDetectionWrapper set them to zero)
            noise_wrapper = (ocatari_wrappers.TrackedImperfectDetectionWrapper if args.noise_tracked_velocity
                             else ocatari_wrappers.ImperfectDetectionWrapper)
            env = noise_wrapper(
                env,
                mislabeling_probability=args.mislabeling_probability,
                failed_detection_probability=args.detection_failure_probability,
                noise_std=args.noise_std,
            )

        env = OCWrapper(env, args.player_name, type_embedding=args.type_embedding,
                        use_polar_coordinates=args.use_polar_coordinates,
                        relative_velocity=args.relative_velocity,
                        include_wh=args.include_wh,
                        zero_player=args.zero_player,
                        normalize=args.normalize_objects,
                        offset=args.offset, exclude_classes=args.exclude)

        return env

    return thunk


class PPOAgent(nn.Module):
    def __init__(self, envs, emb_dim, num_heads, num_blocks, masking, num_object_types, device, args):
        super().__init__()

        self.device = device
        dims = envs.observation_space.shape
        self.num_object_types = num_object_types

        encoder_layer = TransformerEncoderLayer(emb_dim, num_heads,
                                                emb_dim, device=device,
                                                dropout=args.dropout, batch_first=True)
        if masking:
            self.forward = self.mask
            if args.pooling_type == 'max':
                self.pooling = lambda x, mask: torch.max(x * mask.unsqueeze(-1), dim=1)[0]
            elif args.pooling_type == 'mean':
                self.pooling = lambda x, mask: torch.sum(x, dim=1) / torch.sum(mask, dim=1, keepdim=True)
            elif args.pooling_type == 'first':
                self.pooling = lambda x, mask: x[:, 0, :]
            else:
                raise NotImplementedError
        else:
            if args.pooling_type == 'max':
                self.forward = lambda x: torch.max(self.transformer(self.encoder(x)), dim=1)[0]
            elif args.pooling_type == 'mean':
                self.forward = lambda x: torch.mean(self.transformer(self.encoder(x)), dim=1)
            elif args.pooling_type == 'first':
                self.forward = lambda x: self.transformer(self.encoder(x))[:, 0, :]
            else:
                raise NotImplementedError

        in_dim = dims[1]
        self.encoder = nn.Sequential()
        for out_dim in args.encoder_dims:
            self.encoder.append(nn.Linear(in_dim, out_dim, device=device))
            self.encoder.append(nn.ReLU())
            in_dim = out_dim
        self.encoder.append(nn.Linear(in_dim, emb_dim, device=device))

        self.transformer = TransformerEncoder(encoder_layer, num_blocks)
        self.network = nn.Sequential()
        for _ in range(args.num_post_layers):
            self.network.append(nn.Linear(emb_dim, emb_dim, device=device))
            self.network.append(nn.ReLU())
        self.actor = layer_init(nn.Linear(emb_dim, envs.action_space.n, device=device), std=0.01)
        self.critic = layer_init(nn.Linear(emb_dim, 1, device=device), std=1)


    def mask(self, x):
        mask = x[..., :self.num_object_types].sum(dim=-1, dtype=bool)
        mask[(~mask).all(-1)] = True # if there is no object, pass zero matrix

        x = self.transformer(self.encoder(x), src_key_padding_mask=~mask)
        return self.network(self.pooling(x, mask))


    def get_value(self, x):
        return self.critic(self.forward(x))

    def get_action_and_value(self, x, action=None):
        hidden = self.forward(x)
        logits = self.actor(hidden)
        logits[logits.isnan().all(axis=-1)] = 0
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

    def predict(self, x, states=None, **_):
        with torch.no_grad():
            return np.argmax(self.actor(self.forward(torch.Tensor(x).to(self.device))).cpu().numpy(), axis=1), states


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    if args.track:
        import wandb

        run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            dir=args.wandb_dir,
            tags=["Transformer", "new", args.env_id] + (["ORCA", "ORBiT"] if args.player_name != "" else [])
        )
        writer_dir = run.dir
        postfix = dict(url=run.url)
    else:
        writer_dir = f"{args.wandb_dir}/runs/{run_name}"
        postfix = None

    os.makedirs(writer_dir, exist_ok=True)

    # Create RTPT object
    rtpt = RTPT(name_initials=args.author, experiment_name=f'ORBiT_{args.env_id.split("ALE/")[-1].split("-v")[0]}',
                max_iterations=args.num_iterations)

    logger.set_level(args.logging_level)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    logger.debug(f"Using device {device}.")

    # env setup
    envs = SubprocVecEnv(
        [make_env(args.env_id, i, args.capture_video, writer_dir) for i in range(0, args.num_envs)]
    )
    envs = VecNormalize(envs, norm_obs=False, norm_reward=True)

    # TRY NOT TO MODIFY: seeding
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    torch.use_deterministic_algorithms(args.torch_deterministic)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = not args.torch_deterministic
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    set_random_seed(args.seed, args.cuda)
    envs.seed(args.seed)
    envs.action_space.seed(args.seed)

    # assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = PPOAgent(envs, args.emb_dim, args.num_heads, args.num_blocks, args.masking, envs.get_attr("num_object_types", 0)[0], device, args)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs = envs.reset()
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    # Start the RTPT tracking
    rtpt.start()

    pbar = tqdm(range(1, args.num_iterations + 1), postfix=postfix)
    for iteration in pbar:
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        elength = 0
        eorgr = 0
        enewr = 0
        count = 0
        done_in_episode = False

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, next_done, infos = envs.step(action.cpu().numpy())
            # next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if 1 in next_done:
                for info in infos:
                    if "episode" in info:
                        count += 1
                        done_in_episode = True
                        if args.backend == 1 or (args.backend == 2 and args.new_rf):
                            enewr += info["episode"]["r"]
                            eorgr += info["org_reward"]
                        else:
                            eorgr += info["episode"]["r"]
                        elength += info["episode"]["l"]

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # Log episode statistics to W&B
        stats = {"global_step": global_step}
        if done_in_episode:
            pbar.set_description(f"Reward: {eorgr.item() / count:.1f}")
            if args.new_rf:
                stats |= {"charts/Episodic_New_Reward": enewr}
            stats |= {
                "charts/Episodic_Original_Reward": eorgr / count,
                "charts/Episodic_Length": elength / count,
            }

        # Log other statistics
        stats |= {
            "charts/learning_rate": optimizer.param_groups[0]["lr"],
            "losses/value_loss": v_loss.item(),
            "losses/policy_loss": pg_loss.item(),
            "losses/entropy": entropy_loss.item(),
            "losses/old_approx_kl": old_approx_kl.item(),
            "losses/approx_kl": approx_kl.item(),
            "losses/clipfrac": np.mean(clipfracs),
            "losses/explained_variance": explained_var,
            "charts/SPS": int(global_step / (time.time() - start_time)),
        }

        if args.track:
            wandb.log(stats)

        # Update RTPT
        rtpt.step()

    model_path = f"{writer_dir}/{args.exp_name}.cleanrl_model"
    model_data = {
        "model_weights": agent.state_dict(),
        "args": vars(args),
    }
    torch.save(model_data, model_path)
    logger.info(f"model saved to {model_path} in epoch {epoch}")

    if args.track:
        # final performance
        rewards = evaluate(agent, make_env, 10,
                           env_id=args.env_id,
                           capture_video=args.capture_video,
                           run_dir=writer_dir,
                           device=device)
        wandb.log({"FinalReward": np.mean(rewards)})

        # model
        name = f"{args.exp_name}_s{args.seed}_{args.emb_dim}_{args.num_blocks}_{args.num_heads}"
        run.log_model(model_path, name)  # noqa: cannot be undefined

        # video
        if args.capture_video:
            import glob
            list_of_videos = glob.glob(f"{writer_dir}/media/videos/*.mp4")
            latest_video = max(list_of_videos, key=os.path.getctime)
            wandb.log({"video": wandb.Video(latest_video)})

        wandb.finish()

    envs.close()