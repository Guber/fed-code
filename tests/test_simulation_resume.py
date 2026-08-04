import copy
import os

import torch
from torch.utils.data import Subset, TensorDataset

from federated_utils import FederatedLearningSimulation
from fl_compression.registry import get_compression_method


class DeterministicTraining:
    """
    Fake training backend for deterministic resume testing.

    Each local train call adds a fixed constant to all floating-point parameters.
    That makes the full uninterrupted run and the stop/resume run exactly comparable.
    """

    def train(self, model, data_loader):
        state = copy.deepcopy(model.state_dict())
        for k, v in state.items():
            if torch.is_floating_point(v):
                state[k] = v.detach().cpu() + 0.01
            else:
                state[k] = v.detach().cpu()
        return state

    def evaluate(self, model, test_data):
        total = 0.0
        for _, v in model.state_dict().items():
            if torch.is_floating_point(v):
                total += float(v.detach().cpu().float().sum().item())
        return total


def _make_dummy_client_data(num_clients=2, n=8):
    x = torch.zeros(n, 1, 28, 28)
    y = torch.zeros(n, dtype=torch.long)
    ds = TensorDataset(x, y)

    shard_size = n // num_clients
    client_data = []
    for i in range(num_clients):
        lo = i * shard_size
        hi = (i + 1) * shard_size
        client_data.append(Subset(ds, list(range(lo, hi))))
    return client_data, ds


def _build_run_config(run_name: str):
    return {
        "model": "improved_mlp",
        "batch_size": 2,
        "checkpoint_every": 1,
        "run_name": run_name,
        "device": "cpu",
        "adaptive_scale_mode": "none",
        "collect_deltas": False,
        "adaptive_compression": False,
    }


def _make_sim(num_rounds, client_data, test_data, run_config, resume_from=None):
    return FederatedLearningSimulation(
        num_rounds=num_rounds,
        num_clients=len(client_data),
        client_data=client_data,
        test_data=test_data,
        compression=get_compression_method("baseline"),
        training=DeterministicTraining(),
        dataset="mnist",
        update_type="full",
        run_config=run_config,
        downlink_protocol="full",
        resume_from=resume_from,
    )


def test_simulation_can_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    client_data, test_data = _make_dummy_client_data()

    full_run_config = _build_run_config("full_run")
    sim_full = _make_sim(
        num_rounds=2,
        client_data=client_data,
        test_data=test_data,
        run_config=full_run_config,
        resume_from=None,
    )
    acc_full, up_full, down_full = sim_full.run()

    partial_run_config = _build_run_config("resume_run")
    sim_part1 = _make_sim(
        num_rounds=1,
        client_data=client_data,
        test_data=test_data,
        run_config=partial_run_config,
        resume_from=None,
    )
    acc_part1, up_part1, down_part1 = sim_part1.run()

    assert len(acc_part1) == 1
    assert len(up_part1) == len(client_data) * 1
    assert len(down_part1) == 1
    assert sim_part1.run_dir is not None
    assert os.path.exists(os.path.join(sim_part1.run_dir, "latest_checkpoint.pt"))

    resumed_run_config = _build_run_config("resume_run")
    sim_part2 = _make_sim(
        num_rounds=2,
        client_data=client_data,
        test_data=test_data,
        run_config=resumed_run_config,
        resume_from=sim_part1.run_dir,
    )
    acc_res, up_res, down_res = sim_part2.run()

    assert acc_full == acc_res
    assert up_full == up_res
    assert down_full == down_res

    ckpt = torch.load(os.path.join(sim_part2.run_dir, "latest_checkpoint.pt"), map_location="cpu")
    assert ckpt["completed_round"] == 2
    assert ckpt["model"] == "improved_mlp"

    csv_path = os.path.join(sim_part2.run_dir, "training_results.csv")
    assert os.path.exists(csv_path)

    resume_info_path = os.path.join(sim_part2.run_dir, "resume_info.json")
    assert os.path.exists(resume_info_path)