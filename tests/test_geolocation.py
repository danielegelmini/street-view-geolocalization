import pandas as pd
import pytest
import torch

from map_partitioning.s2.partition import s2_partitioning
from map_partitioning.s2.utils import get_s2_cell_id, perform_spatial_train_val_split
from metrics.geospatial import (
    get_predicted_gps, get_weighted_predicted_gps, haversine_km, load_cell_centers,
)
from metrics.geospatial_utils import inverse_spheric_transformation
from models.multi_head_classifier import MultiHeadClassifier
from training.callbacks import EarlyStopping
from training.losses import CrossEntropyWithLabelSmoothing, compute_loss_weights
from utils.paths import get_next_version

CENTERS = """cell_id_token,center_latitude,center_longitude,count,config_name
a,10,10,5,config_1
b,20,20,5,config_1
a,10,10,5,config_2
"""


@pytest.fixture
def centers_csv(tmp_path):
    path = tmp_path / "centers.csv"
    path.write_text(CENTERS)
    return path


def test_haversine_known_distance():
    rome, milan = torch.tensor([[41.9028, 12.4964]]), torch.tensor([[45.4642, 9.1900]])
    assert haversine_km(rome, milan).item() == pytest.approx(477, abs=2)


def test_one_prediction_per_image_when_a_cell_is_in_two_partitionings(centers_csv):
    labels = {"label_config_1": pd.Index(["a", "b"])}
    gps = get_predicted_gps(torch.tensor([0, 1, 0]), load_cell_centers(centers_csv), labels, "cpu")
    assert gps.tolist() == [[10, 10], [20, 20], [10, 10]]


def test_duplicated_cell_centers_are_rejected(centers_csv):
    duplicated = pd.read_csv(centers_csv, index_col=0)
    with pytest.raises(ValueError, match="duplicated"):
        get_predicted_gps(torch.tensor([0]), duplicated, {"label_config_1": pd.Index(["a"])}, "cpu")


def test_coarse_level_can_change_the_predicted_cell():
    hierarchy = pd.DataFrame({
        "config_1": ["a", "b"], "config_2": ["A", "B"],
        "config_1_x": [1.0, 0.0], "config_1_y": [0.0, 1.0], "config_1_z": [0.0, 0.0],
        "config_1_points": [1, 1],
    })
    labels = {"label_config_1": pd.Index(["a", "b"]), "label_config_2": pd.Index(["A", "B"])}
    fine = torch.tensor([[0.1, 0.0]])     # slightly prefers a, at longitude 0
    coarse = torch.tensor([[0.0, 5.0]])   # strongly prefers B, which contains b, at longitude 90
    gps = get_weighted_predicted_gps([fine, coarse], hierarchy, labels, 1, "cpu")
    assert gps[0].tolist() == pytest.approx([0, 90], abs=1e-4)


def test_cartesian_to_latlon():
    assert inverse_spheric_transformation(0, 0, 2) == pytest.approx((90, 0))


def grid_of_points():
    points = pd.DataFrame([(35 + i * 0.05, -100 + j * 0.05) for i in range(20) for j in range(20)],
                          columns=["latitude", "longitude"])
    points["s2_cell"] = [get_s2_cell_id(a, b) for a, b in points.to_numpy()]
    return points


def test_spatial_split_keeps_blocks_together():
    points = grid_of_points()
    train, val = perform_spatial_train_val_split(points, block_level=10)
    blocks = [set(part["s2_cell"].apply(lambda c: c.parent(10).to_token())) for part in (train, val)]
    assert blocks[0].isdisjoint(blocks[1])
    assert len(train) + len(val) == len(points)
    assert 0.8 <= len(train) / len(points) <= 0.85


def test_partitioning_respects_the_maximum_cell_size():
    points = grid_of_points()
    leaves, _, train, _ = s2_partitioning(points, points.head(5).copy(), [{"name": "config_1", "tau_max": 50}])
    assert max(leaf["count"] for leaf in leaves["config_1"]) <= 50
    assert sum(leaf["count"] for leaf in leaves["config_1"]) == len(points)
    assert (train["label_config_1"] != "-1").all()


@pytest.mark.parametrize("use_cbam", [False, True])
def test_model_shapes_and_frozen_backbone(use_cbam):
    backbone = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3), torch.nn.BatchNorm2d(32))
    model = MultiHeadClassifier(backbone, 32, [7, 4], use_cbam=use_cbam).train()
    before = backbone[1].running_mean.clone()
    logits = model(torch.randn(2, 3, 16, 16))
    assert [tuple(x.shape) for x in logits] == [(2, 7), (2, 4)]
    assert torch.equal(before, backbone[1].running_mean)
    assert not any(p.requires_grad for p in backbone.parameters())


def test_label_smoothing_ignores_unknown_cells():
    loss = CrossEntropyWithLabelSmoothing(smoothing=0.1)
    logits = torch.randn(3, 5)
    assert loss(logits, torch.tensor([1, -1, 2])) == pytest.approx(loss(logits[[0, 2]], torch.tensor([1, 2])))


def test_finer_partitionings_weigh_more():
    cell = get_s2_cell_id(35, -100)
    maps = {f"label_config_{i + 1}": pd.Index([cell.parent(level).to_token()])
            for i, level in enumerate((10, 9, 8))}
    weights = compute_loss_weights(maps, [0, 1, 2])
    assert weights.sum().item() == pytest.approx(1)
    assert weights[0] > weights[1] > weights[2]


def test_next_version_follows_the_saved_files(tmp_path):
    assert get_next_version(tmp_path, "model_total") == 1
    (tmp_path / "model_total_v1.json").touch()
    assert get_next_version(tmp_path, "model_total") == 2


def test_early_stopping():
    stopper = EarlyStopping(patience=2, delta_patience=0.0)
    assert [stopper.step(v) for v in (0.5, 0.4, 0.4)] == [False, False, True]
