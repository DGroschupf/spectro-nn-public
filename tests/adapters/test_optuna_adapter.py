"""Unit tests for the Optuna hyperparameter optimization adapter."""

from unittest.mock import MagicMock, patch

from spectro_nn.adapters.optuna_adapter import OptunaAdapter


class TestOptunaAdapter:
    @patch("spectro_nn.adapters.optuna_adapter.optuna")
    def test_constructor_creates_study(self, mock_optuna: MagicMock) -> None:
        """Constructor should call optuna.create_study with correct params."""
        mock_study = MagicMock()
        mock_optuna.create_study.return_value = mock_study

        _ = OptunaAdapter(
            study_name="test-study",
            direction="maximize",
            storage="sqlite:///test.db",
        )

        mock_optuna.create_study.assert_called_once()
        call_kwargs = mock_optuna.create_study.call_args[1]
        assert call_kwargs["study_name"] == "test-study"
        assert call_kwargs["direction"] == "maximize"
        assert call_kwargs["storage"] == "sqlite:///test.db"

    @patch("spectro_nn.adapters.optuna_adapter.optuna")
    def test_study_property_returns_study(self, mock_optuna: MagicMock) -> None:
        """study property should return the underlying optuna.Study."""
        mock_study = MagicMock()
        mock_optuna.create_study.return_value = mock_study

        adapter = OptunaAdapter()
        assert adapter.study is mock_study

    @patch("spectro_nn.adapters.optuna_adapter.optuna")
    def test_optimize_calls_study_optimize(self, mock_optuna: MagicMock) -> None:
        """optimize() should call study.optimize with objective and n_trials."""
        mock_study = MagicMock()
        mock_study.best_params = {"lr": 0.001, "weight": 0.5}
        mock_optuna.create_study.return_value = mock_study

        adapter = OptunaAdapter()

        def objective(trial: object) -> float:
            return 0.5

        _ = adapter.optimize(objective, n_trials=10)

        mock_study.optimize.assert_called_once()
        call_args = mock_study.optimize.call_args
        assert call_args[0][0] is objective
        assert call_args[1]["n_trials"] == 10
        assert call_args[1]["show_progress_bar"] is False

    @patch("spectro_nn.adapters.optuna_adapter.optuna")
    def test_optimize_returns_best_params(self, mock_optuna: MagicMock) -> None:
        """optimize() should return a dict of best_params."""
        mock_study = MagicMock()
        best_params = {"learning_rate": 0.001, "batch_size": 32}
        mock_study.best_params = best_params
        mock_optuna.create_study.return_value = mock_study

        adapter = OptunaAdapter()
        result = adapter.optimize(lambda t: 0.5, n_trials=5)

        assert result == best_params
        assert isinstance(result, dict)

    @patch("spectro_nn.adapters.optuna_adapter.optuna")
    def test_constructor_defaults(self, mock_optuna: MagicMock) -> None:
        """Verify constructor default values are sensible."""
        mock_optuna.create_study.return_value = MagicMock()

        _ = OptunaAdapter()
        call_kwargs = mock_optuna.create_study.call_args[1]

        assert call_kwargs["study_name"] == "spectro-default-study"
        assert call_kwargs["direction"] == "minimize"
        assert call_kwargs["load_if_exists"] is True
