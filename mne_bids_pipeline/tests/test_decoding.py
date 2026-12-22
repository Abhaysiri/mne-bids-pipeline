"""Tests for decoding edge cases."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from mne_bids import BIDSPath

from mne_bids_pipeline import _decoding
from mne_bids_pipeline.steps.sensor import _03_decoding_time_by_time as time_by_time
from mne_bids_pipeline.steps.sensor import _99_group_average as group_average


@pytest.mark.parametrize("score_shape", [(), (7,), (7, 7)])
def test_insufficient_decoding_epochs(
    score_shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Insufficient class counts should produce predictable NaN arrays."""
    messages = []
    monkeypatch.setattr(
        _decoding.logger, "warning", lambda msg, **kwargs: messages.append(msg)
    )

    scores = _decoding._get_nan_decoding_scores_if_insufficient(
        n_cond1=2,
        n_cond2=12,
        n_splits=5,
        score_shape=score_shape,
        contrast_msg="A – B",
    )

    assert scores is not None
    assert scores.shape == (5, *score_shape)
    assert np.isnan(scores).all()
    assert "found 2 and 12" in messages[0]

    assert (
        _decoding._get_nan_decoding_scores_if_insufficient(
            n_cond1=5,
            n_cond2=12,
            n_splits=5,
            score_shape=score_shape,
            contrast_msg="A – B",
        )
        is None
    )


def test_exclude_all_nan_decoding_subjects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only subjects whose entire decoding result is NaN should be excluded."""
    messages = []
    monkeypatch.setattr(
        group_average.logger, "warning", lambda msg, **kwargs: messages.append(msg)
    )
    mean_scores = np.array([[0.6, 0.7], [np.nan, np.nan], [np.nan, 0.8]])

    scores, subjects = group_average._exclude_all_nan_decoding_subjects(
        mean_scores=mean_scores,
        subjects=["01", "02", "03"],
        contrast_msg="A – B",
    )

    assert subjects == ["01", "03"]
    assert np.array_equal(scores, mean_scores[[0, 2]], equal_nan=True)
    assert "02" in messages[0]
    assert "03" not in messages[0]


def test_plot_full_epochs_handles_contrast_specific_effective_n() -> None:
    """The grand-average plot should not assume equal N across contrasts."""
    fig, caption, data = group_average._plot_full_epochs_decoding_scores(
        contrast_names=["A vs. B", "C vs. D"],
        scores=[np.array([0.6, 0.7]), np.array([0.8])],
        metric="roc_auc",
        kind="grand-average",
    )
    try:
        assert data.groupby("Contrast").size().to_dict() == {
            "A vs. B": 2,
            "C vs. D": 1,
        }
        assert "A vs. B: N=2" in caption
        assert "C vs. D: N=1" in caption
    finally:
        plt.close(fig)


@pytest.mark.parametrize("solver", ["lbfgs", "newton-cholesky"])
def test_logreg_no_warnings(solver: str) -> None:
    """Our LogReg should fit without (e.g., deprecation) warnings."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 5))
    y = np.arange(len(X)) % 2
    clf = _decoding.LogReg(random_state=0, solver=solver).fit(X, y)
    assert clf.score(X, y) > 0.5


@pytest.mark.parametrize("time_generalization", [False, True])
def test_time_by_time_report_keeps_all_contrasts(
    time_generalization: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each contrast should keep its own figure in the report."""
    report = mne.Report()
    monkeypatch.setattr(time_by_time, "_open_report", lambda **k: nullcontext(report))
    info = mne.create_info(["Cz", "Pz"], 100.0, "eeg")
    epochs = mne.EpochsArray(
        np.zeros((6, 2, 5)),
        info,
        events=np.c_[np.arange(6) * 10, np.zeros(6, int), np.repeat([1, 2, 3], 2)],
        event_id=dict(a=1, b=2, c=3),
    )
    fname = BIDSPath(
        subject="01", suffix="epo", extension=".fif", datatype="eeg", root=tmp_path,
        check=False,
    )  # fmt: skip
    fname.mkdir()
    epochs.save(fname.fpath)
    cfg = SimpleNamespace(
        conditions=dict(a="a", b="b", c="c"),
        contrasts=[("a", "b"), ("a", "c")],
        all_tasks=[None],
        analyze_channels="all",
        ch_types=["eeg"],
        eeg_reference="average",
        decoding_metric="roc_auc",
        decoding_n_splits=5,  # too few epochs, so no classifier is fitted
        decoding_time_decim=1,
        decoding_time_generalization=time_generalization,
        decoding_time_generalization_decim=1,
    )
    for cond_1, cond_2 in cfg.contrasts:
        time_by_time.run_time_decoding.__wrapped__(
            cfg=cfg,
            exec_params=SimpleNamespace(
                parallel_backend="loky",
                n_jobs=1,
                deriv_root=tmp_path,
                memory_file_method="mtime",
            ),
            subject="01",
            session=None,
            task=None,
            condition1=cond_1,
            condition2=cond_2,
            in_files=dict(epochs=fname),
        )

    titles = [element.name for element in report._content]  # grouped by section
    for contrast in ("a vs. b", "a vs. c"):
        assert f"Decoding over time: {contrast}" in titles
