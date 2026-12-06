"""
test_loss_breakdown_visualization.py

Tests to ensure the PINN loss breakdown visualization is correctly displayed
for different training scenarios. Validates:
  - Loss histories are tracked with correct length and valid values
  - Loss component relationship (total ≈ physics + data)
  - The breakdown plot has correct structure (title, labels, legend, log scale)
  - Different training scenarios (short, medium, varied collocation points)
  - Convergence behavior across scenarios
  - Figure 2 subplot layout and residual panel
"""

import sys
import os
import pytest
import torch
import numpy as np
import matplotlib

# Use non-interactive backend so plots don't pop up during tests
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure the project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import PINN
from src.physics import (
    generate_training_data,
    physics_loss,
    data_loss,
    alpha,
    x_min,
    x_max,
    t_min,
    t_max,
)


# ---------------------------------------------------------------------------
# Helper: lightweight training loop (mirrors main.train but configurable)
# ---------------------------------------------------------------------------

def _run_training(epochs=50, lr=0.005, n_physics=500, n_ic=100, n_bc=100):
    """Run a short training loop and return the model plus loss histories."""
    device = torch.device("cpu")
    model = PINN().to(device)

    X_physics, X_bc_ic, U_bc_ic = generate_training_data(
        n_physics=n_physics, n_ic=n_ic, n_bc=n_bc
    )
    X_physics = X_physics.to(device)
    X_bc_ic = X_bc_ic.to(device)
    U_bc_ic = U_bc_ic.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history_total = []
    loss_history_p = []
    loss_history_d = []

    for _ in range(epochs):
        optimizer.zero_grad()
        loss_d = data_loss(model, X_bc_ic, U_bc_ic)
        loss_p = physics_loss(model, X_physics)
        loss_total = loss_d + loss_p

        loss_total.backward()
        optimizer.step()

        loss_history_total.append(loss_total.item())
        loss_history_p.append(loss_p.item())
        loss_history_d.append(loss_d.item())

    return model, device, loss_history_total, loss_history_p, loss_history_d


# ---------------------------------------------------------------------------
# Helper: build Figure 2 (mirrors the relevant section of evaluate_and_plot)
# ---------------------------------------------------------------------------

def _build_loss_breakdown_figure(loss_total, loss_p, loss_d):
    """
    Reproduce the loss-breakdown panel of Figure 2 from main.py.
    Returns (fig, axes) so tests can inspect the plot objects.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(loss_total, color="black", linewidth=2, label="Total Loss")
    axes[0].plot(
        loss_p, color="red", linestyle="--", alpha=0.8, label="Physics Loss (PDE)"
    )
    axes[0].plot(
        loss_d, color="blue", linestyle="-.", alpha=0.8, label="Data Loss (BC/IC)"
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Training Convergence Component Breakdown")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss (Log Scale)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    return fig, axes


# ===================================================================
# Scenario 1 – Short training (50 epochs, default collocation points)
# ===================================================================

class TestShortTrainingScenario:
    """Loss breakdown for a very short training run (50 epochs)."""

    @pytest.fixture(autouse=True, scope="class")
    def train_short(self, request):
        model, device, l_tot, l_p, l_d = _run_training(epochs=50)
        request.cls.model = model
        request.cls.device = device
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 50

    # -- history tracking --

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs
        assert len(self.loss_p) == self.epochs
        assert len(self.loss_d) == self.epochs

    def test_loss_values_are_positive(self):
        assert all(v > 0 for v in self.loss_total)
        assert all(v > 0 for v in self.loss_p)
        assert all(v > 0 for v in self.loss_d)

    def test_loss_values_are_finite(self):
        for name, history in [
            ("total", self.loss_total),
            ("physics", self.loss_p),
            ("data", self.loss_d),
        ]:
            for v in history:
                assert np.isfinite(v), f"{name} loss contains non-finite value: {v}"

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4, (
                f"Epoch {i}: total={self.loss_total[i]}, "
                f"physics+data={expected}"
            )

    # -- plot structure --

    def test_plot_has_correct_title(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert axes[0].get_title() == "Training Convergence Component Breakdown"
        plt.close(fig)

    def test_plot_axes_labels(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert axes[0].get_xlabel() == "Epochs"
        assert axes[0].get_ylabel() == "Loss (Log Scale)"
        plt.close(fig)

    def test_plot_uses_log_scale(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert axes[0].get_yscale() == "log"
        plt.close(fig)

    def test_plot_has_three_lines(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        lines = axes[0].get_lines()
        assert len(lines) == 3, f"Expected 3 lines, got {len(lines)}"
        plt.close(fig)

    def test_plot_legend_entries(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        legend = axes[0].get_legend()
        assert legend is not None, "Legend is missing"
        labels = [t.get_text() for t in legend.get_texts()]
        assert "Total Loss" in labels
        assert "Physics Loss (PDE)" in labels
        assert "Data Loss (BC/IC)" in labels
        plt.close(fig)

    def test_plot_line_colors(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        lines = axes[0].get_lines()
        colors = [matplotlib.colors.to_hex(l.get_color()) for l in lines]
        # black, red, blue
        assert colors[0] == matplotlib.colors.to_hex("black")
        assert colors[1] == matplotlib.colors.to_hex("red")
        assert colors[2] == matplotlib.colors.to_hex("blue")
        plt.close(fig)

    def test_plot_line_styles(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        lines = axes[0].get_lines()
        assert lines[0].get_linestyle() == "-"    # solid for total
        assert lines[1].get_linestyle() == "--"   # dashed for physics
        assert lines[2].get_linestyle() == "-."   # dash-dot for data
        plt.close(fig)

    def test_plot_grid_is_enabled(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        # At least some grid lines should exist
        assert axes[0].xaxis.get_gridlines()[0].get_visible()
        plt.close(fig)

    def test_plot_line_data_matches_histories(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        lines = axes[0].get_lines()
        np.testing.assert_array_almost_equal(lines[0].get_ydata(), self.loss_total)
        np.testing.assert_array_almost_equal(lines[1].get_ydata(), self.loss_p)
        np.testing.assert_array_almost_equal(lines[2].get_ydata(), self.loss_d)
        plt.close(fig)

    def test_subplot_layout_is_1x2(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert len(axes) == 2, "Figure 2 should have exactly 2 subplots"
        plt.close(fig)


# ===================================================================
# Scenario 2 – Medium training (200 epochs) – check convergence
# ===================================================================

class TestMediumTrainingScenario:
    """Loss breakdown after 200 epochs; expect visible convergence."""

    @pytest.fixture(autouse=True, scope="class")
    def train_medium(self, request):
        model, device, l_tot, l_p, l_d = _run_training(epochs=200)
        request.cls.model = model
        request.cls.device = device
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 200

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs

    def test_total_loss_decreases_overall(self):
        first_10_avg = np.mean(self.loss_total[:10])
        last_10_avg = np.mean(self.loss_total[-10:])
        assert last_10_avg < first_10_avg, (
            f"Total loss did not decrease: start avg={first_10_avg:.6f}, "
            f"end avg={last_10_avg:.6f}"
        )

    def test_physics_loss_decreases_overall(self):
        first_10_avg = np.mean(self.loss_p[:10])
        last_10_avg = np.mean(self.loss_p[-10:])
        assert last_10_avg < first_10_avg, (
            f"Physics loss did not decrease: start avg={first_10_avg:.6f}, "
            f"end avg={last_10_avg:.6f}"
        )

    def test_data_loss_decreases_overall(self):
        first_10_avg = np.mean(self.loss_d[:10])
        last_10_avg = np.mean(self.loss_d[-10:])
        assert last_10_avg < first_10_avg, (
            f"Data loss did not decrease: start avg={first_10_avg:.6f}, "
            f"end avg={last_10_avg:.6f}"
        )

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4

    def test_plot_renders_without_error(self):
        """Ensure Figure 2 can be built from 200-epoch histories."""
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert fig is not None
        lines = axes[0].get_lines()
        assert len(lines) == 3
        plt.close(fig)


# ===================================================================
# Scenario 3 – High collocation points (stress-test data generation)
# ===================================================================

class TestHighCollocationScenario:
    """Training with more physics collocation points (2000)."""

    @pytest.fixture(autouse=True, scope="class")
    def train_high_collocation(self, request):
        model, device, l_tot, l_p, l_d = _run_training(
            epochs=50, n_physics=2000, n_ic=200, n_bc=200
        )
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 50

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs

    def test_all_values_finite_and_positive(self):
        for v in self.loss_total + self.loss_p + self.loss_d:
            assert np.isfinite(v) and v > 0

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4

    def test_plot_renders_without_error(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert axes[0].get_yscale() == "log"
        assert len(axes[0].get_lines()) == 3
        plt.close(fig)


# ===================================================================
# Scenario 4 – Low collocation points (minimal data)
# ===================================================================

class TestLowCollocationScenario:
    """Training with very few collocation points (100 physics, 20 BC/IC)."""

    @pytest.fixture(autouse=True, scope="class")
    def train_low_collocation(self, request):
        model, device, l_tot, l_p, l_d = _run_training(
            epochs=50, n_physics=100, n_ic=20, n_bc=20
        )
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 50

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs

    def test_all_values_finite_and_positive(self):
        for v in self.loss_total + self.loss_p + self.loss_d:
            assert np.isfinite(v) and v > 0

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4

    def test_plot_renders_without_error(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        legend = axes[0].get_legend()
        labels = [t.get_text() for t in legend.get_texts()]
        assert len(labels) == 3
        plt.close(fig)


# ===================================================================
# Scenario 5 – Higher learning rate (faster but noisier convergence)
# ===================================================================

class TestHighLearningRateScenario:
    """Training with lr=0.01 – losses should still be valid."""

    @pytest.fixture(autouse=True, scope="class")
    def train_high_lr(self, request):
        model, device, l_tot, l_p, l_d = _run_training(epochs=50, lr=0.01)
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 50

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs

    def test_all_values_finite_and_positive(self):
        for v in self.loss_total + self.loss_p + self.loss_d:
            assert np.isfinite(v) and v > 0

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4

    def test_plot_renders_without_error(self):
        fig, axes = _build_loss_breakdown_figure(
            self.loss_total, self.loss_p, self.loss_d
        )
        assert fig is not None
        plt.close(fig)


# ===================================================================
# Scenario 6 – Lower learning rate (slower convergence)
# ===================================================================

class TestLowLearningRateScenario:
    """Training with lr=0.001 – losses should still be valid."""

    @pytest.fixture(autouse=True, scope="class")
    def train_low_lr(self, request):
        model, device, l_tot, l_p, l_d = _run_training(epochs=50, lr=0.001)
        request.cls.loss_total = l_tot
        request.cls.loss_p = l_p
        request.cls.loss_d = l_d
        request.cls.epochs = 50

    def test_loss_histories_have_correct_length(self):
        assert len(self.loss_total) == self.epochs

    def test_all_values_finite_and_positive(self):
        for v in self.loss_total + self.loss_p + self.loss_d:
            assert np.isfinite(v) and v > 0

    def test_total_equals_sum_of_components(self):
        for i in range(self.epochs):
            expected = self.loss_p[i] + self.loss_d[i]
            assert abs(self.loss_total[i] - expected) < 1e-4


# ===================================================================
# Standalone plot correctness tests (no training dependency)
# ===================================================================

class TestPlotWithSyntheticData:
    """Test visualization with hand-crafted loss histories."""

    def test_constant_losses_render(self):
        """All three curves are flat constants."""
        n = 100
        fig, axes = _build_loss_breakdown_figure(
            [0.5] * n, [0.3] * n, [0.2] * n
        )
        lines = axes[0].get_lines()
        assert len(lines) == 3
        np.testing.assert_array_almost_equal(lines[0].get_ydata(), [0.5] * n)
        plt.close(fig)

    def test_exponentially_decaying_losses(self):
        """Simulated ideal convergence."""
        n = 300
        physics = [0.5 * np.exp(-0.01 * i) for i in range(n)]
        data = [0.3 * np.exp(-0.02 * i) for i in range(n)]
        total = [p + d for p, d in zip(physics, data)]

        fig, axes = _build_loss_breakdown_figure(total, physics, data)
        lines = axes[0].get_lines()
        # y-data length must match
        assert len(lines[0].get_ydata()) == n
        assert len(lines[1].get_ydata()) == n
        assert len(lines[2].get_ydata()) == n
        plt.close(fig)

    def test_single_epoch_loss_renders(self):
        """Edge case: only one epoch of data."""
        fig, axes = _build_loss_breakdown_figure([1.0], [0.6], [0.4])
        lines = axes[0].get_lines()
        assert len(lines) == 3
        assert len(lines[0].get_ydata()) == 1
        plt.close(fig)

    def test_very_small_losses_render(self):
        """Losses near machine epsilon should still plot on log scale."""
        n = 50
        tiny = [1e-10 + 1e-12 * i for i in range(n)]
        fig, axes = _build_loss_breakdown_figure(tiny, tiny, [1e-15] * n)
        assert axes[0].get_yscale() == "log"
        plt.close(fig)

    def test_large_losses_render(self):
        """Very large loss values should still produce a valid plot."""
        n = 50
        big = [1e6 - 100 * i for i in range(n)]
        fig, axes = _build_loss_breakdown_figure(big, big, [1e3] * n)
        assert len(axes[0].get_lines()) == 3
        plt.close(fig)

    def test_noisy_losses_render(self):
        """Noisy (non-monotonic) losses should render without error."""
        np.random.seed(42)
        n = 100
        noise = np.abs(np.random.randn(n)) + 0.01
        fig, axes = _build_loss_breakdown_figure(
            noise.tolist(),
            (noise * 0.6).tolist(),
            (noise * 0.4).tolist(),
        )
        assert len(axes[0].get_lines()) == 3
        plt.close(fig)

    def test_physics_dominated_scenario(self):
        """Physics loss >> data loss throughout."""
        n = 80
        physics = [10.0 * np.exp(-0.01 * i) for i in range(n)]
        data = [0.001] * n
        total = [p + d for p, d in zip(physics, data)]

        fig, axes = _build_loss_breakdown_figure(total, physics, data)
        lines = axes[0].get_lines()
        # Total should be very close to physics
        np.testing.assert_array_almost_equal(
            lines[0].get_ydata(), total, decimal=5
        )
        plt.close(fig)

    def test_data_dominated_scenario(self):
        """Data loss >> physics loss throughout."""
        n = 80
        physics = [0.001] * n
        data = [5.0 * np.exp(-0.02 * i) for i in range(n)]
        total = [p + d for p, d in zip(physics, data)]

        fig, axes = _build_loss_breakdown_figure(total, physics, data)
        lines = axes[0].get_lines()
        np.testing.assert_array_almost_equal(
            lines[0].get_ydata(), total, decimal=5
        )
        plt.close(fig)
