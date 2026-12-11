import logging

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import seismometer.data.pandas_helpers as undertest
from seismometer.data.loader.prediction import _arrow_string_dtype

# region test helpers
DEFAULT_PRED_TIME_STR = "2024-02-01 01:00:00"
DEFAULT_TIME = pd.Timestamp("2024-02-01 12:00:00")
DAY = pd.Timedelta(days=1)


def create_event_table(ids, ctxs, event_labels, event_offsets=None, event_values=None, event_times=None):
    count = len(event_times)
    return pd.DataFrame(
        {
            "Id": [str(i) for i in (ids * count if len(ids) == 1 else ids)],
            "CtxId": ctxs * count if len(ctxs) == 1 else ctxs,
            "Type": event_labels,
            "Time": event_times,
            "Value": event_values,
        }
    )


def create_prediction_table(ids, ctxs, predtimes):
    count = len(predtimes)
    return pd.DataFrame(
        {
            "Id": [str(i) for i in (ids * count if len(ids) == 1 else ids)],
            "CtxId": ctxs * count if len(ctxs) == 1 else ctxs,
            "PredictTime": pd.to_datetime(predtimes),
        }
    )


def create_pred_event_frame(event, labels, times):
    return pd.DataFrame({undertest.event_value(event): labels, undertest.event_time(event): pd.to_datetime(times)})


# endregion


class TestMergeWindowedEvent:
    @pytest.mark.parametrize(
        "id_, ctx, event_val, event_time, window, window_offset, out_time, out_val",
        [
            #
            # No event impute to negative
            pytest.param(0, 0, 1, None, 10, 0, None, 1, id="pos val no event: no change"),
            pytest.param(0, 1, 0, None, 10, 0, None, 0, id="neg val no event: no change"),
            pytest.param(0, 2, None, None, 10, 0, None, 0, id="null val no event: impute negative"),
            #
            # Predictions far away from event (early-predicition) have associated event cleared out
            pytest.param(
                1, 0, 1, "2024-02-01 12:00:00", 10, 0, None, 0, id="pos val before_window: clear time+impute neg"
            ),
            pytest.param(1, 1, 0, "2024-02-01 12:00:00", 10, 0, None, 0, id="neg val before_window: clear time"),
            pytest.param(
                1,
                2,
                None,
                "2024-02-01 12:00:00",
                10,
                0,
                None,
                0,
                id="null val before_window: no time or event",
            ),
            #
            # Predictions near event (in-window predicition) stay the same
            pytest.param(
                2, 0, 1, "2024-02-01 12:00:00", 12, 0, "2024-02-01 12:00:00", 1, id="pos val in_window: no change"
            ),
            pytest.param(
                2, 1, 0, "2024-02-01 12:00:00", 12, 0, "2024-02-01 12:00:00", 0, id="neg val in_window: no change"
            ),
            pytest.param(
                2, 2, None, "2024-02-01 12:00:00", 12, 0, "2024-02-01 12:00:00", 1, id="null in_window: impute+"
            ),
            #
            # Predictions for positive labels after last event(late prediction) are no time and imputed to negative,
            # but keep time
            pytest.param(
                3,
                0,
                1,
                "2024-01-31 12:00:00",
                12,
                0,
                None,
                0,
                id="pos val late time: NaT+0",
            ),
            pytest.param(
                3,
                1,
                0,
                "2024-01-31 12:00:00",
                12,
                0,
                None,
                0,
                id="neg val late time:  NaT+0",
            ),
            pytest.param(
                3,
                2,
                None,
                "2024-01-31 12:00:00",
                12,
                0,
                None,
                0,
                id="null val late time:  NaT+0",
            ),
            #
            # predictions at edge of window count
            pytest.param(
                4, 0, 1, "2024-02-01 12:00:00", 11, 0, "2024-02-01 12:00:00", 1, id="pos val window start: no change"
            ),
            pytest.param(
                4, 1, 0, "2024-02-01 12:00:00", 11, 0, "2024-02-01 12:00:00", 0, id="neg val window start: no change"
            ),
            pytest.param(
                4,
                2,
                None,
                "2024-02-01 12:00:00",
                11,
                0,
                "2024-02-01 12:00:00",
                1,
                id="null val window start: impute positive",
            ),
            pytest.param(
                4,
                3,
                1,
                "2024-02-01 01:00:00",
                10,
                0,
                "2024-02-01 01:00:00",
                1,
                id="pos val pred=event times: no change",
            ),
            pytest.param(
                4,
                4,
                0,
                "2024-02-01 01:00:00",
                10,
                0,
                "2024-02-01 01:00:00",
                0,
                id="neg val pred=event times: no change",
            ),
            pytest.param(
                4,
                5,
                None,
                "2024-02-01 01:00:00",
                10,
                0,
                "2024-02-01 01:00:00",
                1,
                id="null val pred=event times: impute positve",
            ),
            #
            # offsets
            pytest.param(
                5,
                0,
                1,
                "2024-02-01 12:00:00",
                10,
                2,
                "2024-02-01 12:00:00",
                1,
                id="offset catches earlier case; like 1.0",
            ),
            pytest.param(
                5,
                0,
                1,
                "2024-02-01 01:00:00",
                10,
                2,
                None,
                0,
                id="offset misses near event; like 4.3",
            ),
            pytest.param(
                5, 0, 1, "2024-02-11 12:00:00", None, 0, "2024-02-11 12:00:00", 1, id="no window keep longago event"
            ),
        ],
    )
    def test_merge_with_single_prediction(
        self, id_, ctx, event_val, event_time, window, window_offset, out_time, out_val
    ):
        event_name = "TestEvent"

        events = create_event_table(
            [id_], [ctx], event_name, event_times=[pd.Timestamp(event_time)], event_values=[event_val]
        )
        predictions = create_prediction_table([id_], [ctx], [DEFAULT_PRED_TIME_STR])

        expected = create_pred_event_frame(event_name, [out_val], [out_time])
        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id", "CtxId"],
            min_leadtime_hrs=window_offset,
            window_hrs=window,
        )

        # Assert the output contains the expected columns and values
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    @pytest.mark.parametrize(
        "id_, ctx, event_vals, event_times, window, window_offset, out_time, out_val",
        [
            # grouped events (both late/early/missing)
            #                  event_vals    event_times window
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 12:00:00", "2024-02-01 13:00:00"],
                24,
                0,
                "2024-02-01 12:00:00",
                1,
                id="two later events: closest value",
            ),
            pytest.param(
                0,
                0,
                [0, 1],
                ["2024-02-01 12:00:00", "2024-02-01 13:00:00"],
                24,
                0,
                "2024-02-01 12:00:00",
                0,
                id="two later events: closest",
            ),
            pytest.param(
                0,
                0,
                [1, 1],
                ["2024-02-01 20:00:00", "2024-02-01 16:00:00"],
                24,
                0,
                "2024-02-01 16:00:00",
                1,
                id="two later out of order events: closest by time",
            ),
            pytest.param(
                0,
                0,
                [None, None],
                ["2024-02-01 12:00:00", "2024-02-01 13:00:00"],
                24,
                0,
                "2024-02-01 12:00:00",
                1,
                id="two later events: impute positive",
            ),
            pytest.param(0, 0, [None, None], [None, None], 24, 0, None, 0, id="two without times: impute negative"),
            pytest.param(
                0,
                0,
                [0, 1],
                ["2024-01-31 12:00:00", "2024-01-31 11:00:00"],
                1,
                0,
                None,
                0,
                id="two events before prediction: NaT+0",
            ),
            pytest.param(
                0,
                0,
                [0, 1],
                ["2024-01-31 11:00:00", "2024-01-31 12:00:00"],
                1,
                0,
                None,
                0,
                id="two events before prediction: Nat+0",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 20:00:00", "2024-02-01 16:00:00"],
                1,
                0,
                None,
                0,
                id="two early out of order events: keep neither",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 16:00:00", "2024-02-01 20:00:00"],
                1,
                0,
                None,
                0,
                id="two early events: keep neither",
            ),
            # split events
            # -24hr event is before prediction (late score)
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 12:00:00", "2024-01-31 12:00:00"],
                12,
                0,
                "2024-02-01 12:00:00",
                1,
                id="late and inwindow score: in window",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-01-31 12:00:00", "2024-02-01 12:00:00"],
                12,
                0,
                "2024-02-01 12:00:00",
                0,
                id="late and inwindow ooo: in window",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-01-31 12:00:00", "2024-02-01 20:00:00"],
                12,
                0,
                None,
                0,
                id="late and early score: NaT+0",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 20:00:00", "2024-01-31 12:00:00"],
                12,
                0,
                None,
                0,
                id="late and early score ooo: NaT+0",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-01-31 12:00:00", None],
                12,
                0,
                None,
                0,
                id="late and no time: prioritize known time ('late score')",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                [None, "2024-01-31 12:00:00"],
                12,
                0,
                None,
                0,
                id="late and no time ooo: ",
            ),
            #
            # +8hr event is 19hr after prediction (early score)
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 12:00:00", "2024-02-01 20:00:00"],
                12,
                0,
                "2024-02-01 12:00:00",
                1,
                id="inwindow and early score: keeps inwindow",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 20:00:00", "2024-02-01 12:00:00"],
                12,
                0,
                "2024-02-01 12:00:00",
                0,
                id="inwindow and early score ooo: keeps inwindow",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 20:00:00", None],
                12,
                0,
                None,
                0,
                id="early score and no time: no time or event ",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                [None, "2024-02-01 20:00:00"],
                12,
                0,
                None,
                0,
                id="early score and no time ooo: no time or event",
            ),
            #
            # inwindow
            pytest.param(
                0,
                0,
                [1, 0],
                [None, "2024-02-01 12:00:00"],
                12,
                0,
                "2024-02-01 12:00:00",
                0,
                id="inwindow and no time: keep in window",
            ),
            pytest.param(
                0,
                0,
                [1, 0],
                ["2024-02-01 12:00:00", None],
                12,
                0,
                "2024-02-01 12:00:00",
                1,
                id="inwindow and no time ooo: keep in window",
            ),
        ],
    )
    def test_merge_two_events(self, id_, ctx, event_vals, event_times, window, window_offset, out_time, out_val):
        event_name = "TestEvent"
        events = create_event_table(
            [id_], [ctx], event_name, event_times=[pd.Timestamp(time) for time in event_times], event_values=event_vals
        )
        predictions = create_prediction_table([id_], [ctx], [DEFAULT_PRED_TIME_STR])

        expected = create_pred_event_frame(event_name, [out_val], [out_time])
        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id", "CtxId"],
            min_leadtime_hrs=window_offset,
            window_hrs=window,
        )

        # Assert the output contains the expected columns and values
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    @pytest.mark.parametrize(
        "window, window_offset, expected_dates, expected_vals",
        [
            pytest.param(
                12,
                0,
                [None, "2024-02-02 12:00:00", "2024-02-02 12:00:00", None, None],
                [0.0, 2, 2, 0, 0],
                id="base lookback",
            ),
            pytest.param(
                12,
                2,
                [None, "2024-02-02 12:00:00", None, None, None],
                [0.0, 2, 0, 0, 0],
                id="offset out of middle pred window",
            ),
            pytest.param(
                12,
                -2,
                [None, "2024-02-02 12:00:00", "2024-02-02 12:00:00", None, None],
                [0.0, 2, 2, 0, 0],
                id="offset allow future for third event",
            ),
            pytest.param(
                1.5,
                0,
                [None, None, "2024-02-02 12:00:00", None, None],
                [0.0, 0, 2, 0, 0],
                id="reduce window out of second event",
            ),
        ],
    )
    def test_merge_multi_predictions(self, window, window_offset, expected_dates, expected_vals):
        id_ = 1
        ctx = 1
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2030-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
            ]
        )
        expected_times = [pd.Timestamp(d) for d in expected_dates]

        predictions = create_prediction_table([id_], [ctx], predtimes)
        events = create_event_table(
            [id_], [ctx], event_name, event_times=event_times, event_values=range(len(event_times))
        )

        expected = create_pred_event_frame(event_name, expected_vals, expected_times)
        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id", "CtxId"],
            min_leadtime_hrs=window_offset,
            window_hrs=window,
        )

        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_multiple_ids(self):
        # First two multi predictions cases, adjusted to have same offset
        ids = np.repeat([1, 2], 5)
        ctxs = np.repeat([1], 10)
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2030-12-31 23:59:59",
            "2020-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2030-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
            ]
        )
        expected_times = pd.to_datetime(
            [
                None,
                "2024-02-02 12:00:00",
                "2024-02-02 12:00:00",
                None,
                None,
                None,
                "2024-02-02 12:00:00",
                None,
                None,
                None,
            ]
        )
        expected_vals = np.hstack(([0.0, 2, 2, 0, 0], np.add([-5.0, 2, -5, -5, -5], 5)))  # -5+5=0
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            ids, ctxs, event_name, event_times=event_times, event_values=range(len(event_times))
        )

        expected = create_pred_event_frame(event_name, expected_vals, expected_times)
        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id", "CtxId"], min_leadtime_hrs=0, window_hrs=12
        )
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(
            drop=True
        )  # sort is for human comparison

        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_multiple_ctxs(self):
        # First two multi predictions cases, adjusted to have same offset
        ids = np.repeat([1], 10)
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2030-12-31 23:59:59",
            "2020-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2030-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
            ]
        )
        expected_times = pd.to_datetime(
            [
                None,
                "2024-02-02 12:00:00",
                "2024-02-02 12:00:00",
                None,
                None,
                None,
                "2024-02-02 12:00:00",
                None,
                None,
                None,
            ]
        )
        expected_vals = np.hstack(([0.0, 2, 2, 0, 0], np.add([-5.0, 2, -5, -5, -5], 5)))  # -5+5=0
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            ids, ctxs, event_name, event_times=event_times, event_values=range(len(event_times))
        )

        expected = create_pred_event_frame(event_name, expected_vals, expected_times)
        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id", "CtxId"], min_leadtime_hrs=0, window_hrs=12
        )
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(
            drop=True
        )  # sort is for human comparison

        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_no_shared_keys_errors(self):
        # First two multi predictions cases, adjusted to have same offset
        ids = np.repeat([1], 10)
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2030-12-31 23:59:59",
            "2020-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2030-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
                "2024-02-04 12:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            ids, ctxs, event_name, event_times=event_times, event_values=range(len(event_times))
        )
        events = events.rename(columns={"Id": "Id_", "CtxId": "CtxId_"})  # break key match

        with pytest.raises(ValueError, match="No common keys"):
            _ = undertest.merge_windowed_event(
                predictions, "PredictTime", events, event_name, ["Id", "CtxId"], min_leadtime_hrs=0, window_hrs=12
            )

    def test_no_events_adds_nothing(self):
        # First two multi predictions cases, adjusted to have same offset
        ids = np.repeat([1], 10)
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2030-12-31 23:59:59",
            "2020-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2030-12-31 23:59:59",
        ]
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = pd.DataFrame(columns=["Id", "CtxId", "Type", "Time", "Value"])

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id", "CtxId"], min_leadtime_hrs=0, window_hrs=12
        )

        pdt.assert_frame_equal(actual, predictions.sort_values("PredictTime", kind="mergesort"), check_dtype=False)

    def test_ctx_not_key_not_added(self):
        # Use two ctxs
        ids = np.repeat([1], 10)
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-12-31 23:59:59",
            "2024-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2024-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 12:00:00",
                pd.NA,
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table([1, 1], [1, 2], event_name, event_times=event_times, event_values=[10, 20])

        expected_vals = [10, 0, 0, 0, 0, 10, 0, 0, 0, 0]
        expected_times = ["2024-01-01 12:00:00", None, None, None, None, "2024-01-01 12:00:00", None, None, None, None]
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id"], min_leadtime_hrs=0, window_hrs=12
        )

        # No CtxId_x
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_some_nat_warn_and_dropped(self, caplog):
        # Use two ctxs
        ids = np.repeat([1], 10)
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-12-31 23:59:59",
            "2024-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2024-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 12:00:00",
                pd.NA,
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table([1, 1], [1, 2], event_name, event_times=event_times, event_values=[10, 20])

        expected_vals = [10, 0, 0, 0, 0, 10, 0, 0, 0, 0]
        expected_times = ["2024-01-01 12:00:00", None, None, None, None, "2024-01-01 12:00:00", None, None, None, None]
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        with caplog.at_level(logging.WARNING, logger="seismometer"):
            actual = undertest.merge_windowed_event(
                predictions, "PredictTime", events, event_name, ["Id"], min_leadtime_hrs=0, window_hrs=12
            )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

        assert len(caplog.records) == 1
        assert "Inconsistent" in caplog.text

    def test_no_times_warn_and_merges(self, caplog):
        # Use two ctxs
        ids = np.repeat([1], 10).astype("int64")
        ctxs = np.repeat([1, 2], 5)
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-12-31 23:59:59",
            "2024-01-01 01:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
            "2024-02-02 16:00:00",
            "2024-12-31 23:59:59",
        ]
        event_times = pd.to_datetime(
            [
                pd.NA,
                pd.NA,
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table([1, 1], [1, 2], event_name, event_times=event_times, event_values=[10, 20])

        expected_vals = [10.0, 10, 10, 10, 10, 20, 20, 20, 20, 20]
        expected_times = [None] * 10
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        with caplog.at_level(logging.WARNING, logger="seismometer"):
            actual = undertest.merge_windowed_event(
                predictions, "PredictTime", events, event_name, ["Id", "CtxId"], min_leadtime_hrs=0, window_hrs=12
            )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

        assert len(caplog.records) == 1
        assert "No times" in caplog.text

    def test_merge_first(self):
        # Test merge_windowed_event with merge strategy equal to first
        ids = [1, 2, 3]
        ctxs = [1, 2, 3]
        event_name = "TestEvent"
        predtimes = [
            "2023-12-31 14:00:00",
            "2024-01-01 01:00:00",
            "2024-02-02 10:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:01",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:01",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-12-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5 + [3] * 5,
            [x for x in range(1, 16)],
            event_name,
            event_times=event_times,
            event_values=[1] * 15,
        )

        expected_vals = [1, 0, 0]
        # For the second row, eventhough "2024-01-01 01:00:00" is a valid time, we first merge with "first" strategy
        # which gives us "2024-01-01 00:00:01" and then filter it out as it is before the scoring time.
        expected_times = ["2024-01-01 00:00:01", pd.NA, pd.NA]
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id"],
            min_leadtime_hrs=0,
            window_hrs=12,
            merge_strategy="first",
        )

        # No CtxId_x
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    @pytest.mark.parametrize(
        "predtimes, expected_vals, expected_times, min_leadtime_hrs",
        [
            (["2024-01-02 01:00:00", "2024-01-01 10:00:00"], [0, 1], [pd.NA, "2024-01-01 11:00:00"], 0),
            # Nearest Before: Prediction time is before the event time
            (
                ["2024-01-01 00:00:00", "2024-01-01 00:30:00"],  # Before the first event time
                [1, 1],
                ["2024-01-01 01:00:00", "2024-01-01 01:00:00"],
                0,
            ),
            # Nearest After: Prediction time is after the event time
            (
                ["2024-01-01 12:30:00", "2024-01-01 12:45:00"],  # After the last event time within the window
                [1, 1],
                ["2024-01-01 11:00:00", "2024-01-01 12:00:00"],
                -2,
            ),
        ],
    )
    def test_merge_nearest(self, predtimes, expected_vals, expected_times, min_leadtime_hrs):
        # Test merge_windowed_event with merge strategy equal to nearest
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 03:00:00",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 12:00:00",
                "2024-01-01 08:00:00",
                "2024-12-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, [x for x in range(1, 11)], event_name, event_times=event_times, event_values=[1] * 10
        )

        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id"],
            min_leadtime_hrs=min_leadtime_hrs,
            window_hrs=12,
            merge_strategy="nearest",
        )

        # No CtxId_x
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_merge_last(self):
        # Test merge_windowed_event with merge strategy equal to last
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-12-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, [x for x in range(1, 11)], event_name, event_times=event_times, event_values=[1] * 10
        )

        expected_vals = [1, 0]
        expected_times = [
            "2024-01-01 11:00:00",
            pd.NA,
        ]  # second event is NaN because the last event is outside the time range
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id"],
            min_leadtime_hrs=0,
            window_hrs=12,
            merge_strategy="last",
        )

        # No CtxId_x
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_invalid_merge_strategy(self):
        # First two multi predictions cases, adjusted to have same offset
        ids = np.repeat([1], 4)
        ctxs = np.repeat([1, 2], 2)
        event_name = "TestEvent"
        predtimes = [
            "2020-01-01 01:00:00",
            "2024-02-02 10:00:00",
            "2024-02-02 12:00:00",
            "2024-02-02 14:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-31 12:00:00",
                "2024-02-01 12:00:00",
                "2024-02-02 12:00:00",
                "2024-02-03 12:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            ids, ctxs, event_name, event_times=event_times, event_values=range(len(event_times))
        )

        merge_strat = "invalid"
        with pytest.raises(ValueError, match="Invalid merge strategy"):
            _ = undertest.merge_windowed_event(
                predictions,
                "PredictTime",
                events,
                event_name,
                ["Id", "CtxId"],
                min_leadtime_hrs=0,
                window_hrs=12,
                merge_strategy=merge_strat,
            )

    def test_impute_value(self):
        # Test merge_windowed_event with impute_val specified
        ids = [1, 2, 3, 4]
        ctxs = [1, 2, 3, 4]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 10:00:00",
            "2024-01-01 09:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                pd.NaT,
                pd.NaT,
                pd.NaT,
                pd.NaT,
                pd.NaT,
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-12-01 00:00:00",
                "2024-12-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5 + [4],
            list(range(1, 12)),
            event_name,
            event_times=event_times,
            event_values=[1] * 5 + [None] * 5 + [1],
        )

        expected_vals = ["0.0", "100.0", "0.0", "1.0"]
        expected_times = [
            pd.NaT,
            "2024-01-01 01:00:00",
            pd.NaT,
            "2024-12-01 00:00:00",
        ]
        expected = create_pred_event_frame(event_name, expected_vals, expected_times)
        expected[f"{event_name}_Value"] = pd.Series(expected_vals, dtype="string")  # pandas infers numeric

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id"],
            merge_strategy="first",
            event_base_val_dtype="string",
            impute_val_with_time="100",  # must be compatible with other data even if string
        )

        # No CtxId_x
        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_bool_values_outside_window_are_cleared(self):
        # every prediction matches an event, so the value column is still bool when the window clears one
        event_name = "TestEvent"
        predictions = create_prediction_table([1, 2, 3], [1, 2, 3], [DEFAULT_PRED_TIME_STR] * 3)
        event_times = pd.to_datetime(["2024-02-01 03:00:00", "2024-02-01 04:00:00", "2024-02-03 01:00:00"])
        events = create_event_table(
            [1, 2, 3], [1, 2, 3], event_name, event_times=event_times, event_values=[True, False, True]
        )
        expected = create_pred_event_frame(
            event_name, [1.0, 0.0, 0.0], ["2024-02-01 03:00:00", "2024-02-01 04:00:00", None]
        )

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id", "CtxId"], window_hrs=12
        )

        actual = actual.sort_values(by="Id").reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)


class TestMergeEventCounts:
    def test_merge_count_single_pk(self):
        # Test merge_windowed_event with merge strategy of "count" and a single primary key
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, list(range(1, 11)), event_name, event_times=event_times, event_values=[1] * 10
        )

        expected_vals = [5, 5]  # Expect both IDs to have 5 events of value "1"
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", "1"): expected_vals})

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id"], merge_strategy="count"
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_merge_count_object_keys_of_mixed_types(self):
        # pandas 3 raises sorting object keys that mix ints and strings
        predictions = pd.DataFrame(
            {"Id": pd.Series([3, "k1"], dtype=object), "PredictTime": pd.to_datetime(["2024-01-01"] * 2)}
        )
        events = pd.DataFrame(
            {
                "Id": pd.Series([3, 3, "k1"], dtype=object),
                "Type": "TestEvent",
                "Time": pd.to_datetime(["2024-01-01 01:00"] * 3),
                "Value": [1, 1, 2],
            }
        )

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, "TestEvent", ["Id"], merge_strategy="count"
        )

        counts = [undertest.event_value_count("TestEvent", value) for value in ("1", "2")]
        assert actual[counts].values.tolist() == [[2, 0], [0, 1]]

    def test_merge_count_double_pk(self):
        # Test merge_windowed_event with merge strategy of "count" and a double primary key
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5,
            [1] * 2 + [3] * 3 + [2] * 4 + [1],  # 2 Secondary keys match for the first ID and 4 match for the second ID
            event_name,
            event_times=event_times,
            event_values=[1] * 10,
        )

        expected_vals = [2, 4]  # Expect ID 1 to have value of 2 and ID 2 to have value of 4
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", "1"): expected_vals})

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id", "CtxId"], merge_strategy="count"
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_merge_count_missing_values(self):
        # Test merge_windowed_event with merge strategy of "count" and some event times missing
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 2 + [None] * 3 + [2] * 4 + [None],
            list(range(1, 11)),
            event_name,
            event_times=event_times,
            event_values=[1] * 10,
        )

        expected_vals = [2, 4]  # Expect ID 1 to have value of 2 and ID 2 to have value of 4
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", "1"): expected_vals})

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id"], merge_strategy="count"
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
        return

    def test_merge_count_some_times_missing(self, caplog):
        # Test merge_windowed_event with merge strategy of "count" and some event times missing
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                None,
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                None,
                None,
                "2024-01-01 03:00:00",
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, list(range(1, 11)), event_name, event_times=event_times, event_values=[1] * 10
        )

        expected_vals = [4, 3]  # Expect ID 1 to have value of 4 and ID 2 to have value of 3
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", "1"): expected_vals})

        with caplog.at_level(logging.WARNING, logger="seismometer"):
            actual = undertest.merge_windowed_event(
                predictions,
                "PredictTime",
                events,
                event_name,
                ["Id"],
                window_hrs=12,
                min_leadtime_hrs=0,
                merge_strategy="count",
            )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

        assert len(caplog.records) == 1
        assert "Found 3 rows" in caplog.text

    def test_merge_count_all_times_missing(self):
        # Test merge_windowed_event with merge strategy of "count" all event times missing
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = [None] * 10

        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, [1] * 10, event_name, event_times=event_times, event_values=[1] * 10
        )

        expected = predictions  # We don't expect the predictions frame to change if no times present

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            [
                "Id",
            ],
            merge_strategy="count",
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_merge_count_window_hrs(self):
        # Test merge_windowed_event with merge strategy of "count" and a defined window
        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]
        event_times = pd.to_datetime(
            [
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 09:00:00",
                "2024-01-01 08:00:00",
                "2024-01-01 00:00:00",  # Before prediction
                "2024-01-01 01:00:00",
                "2024-01-01 11:00:00",
                "2024-01-01 18:00:00",  # Outside window
                "2024-01-03 08:00:00",  # Outside window
                "2024-01-01 00:00:00",  # Before prediction
            ]
        )
        predictions = create_prediction_table(ids, ctxs, predtimes)
        events = create_event_table(
            [1] * 5 + [2] * 5, list(range(1, 11)), event_name, event_times=event_times, event_values=[1] * 10
        )

        expected_vals = [4, 2]  # Expect both IDs to have 5 events of value "1"
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", "1"): expected_vals})

        actual = undertest.merge_windowed_event(
            predictions,
            "PredictTime",
            events,
            event_name,
            ["Id"],
            min_leadtime_hrs=0,
            window_hrs=12,
            merge_strategy="count",
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)

    def test_merge_count_max_columns(self):
        # Test merge_windowed_event with merge strategy of "count" with more event values than allowed
        from seismometer.data.pandas_helpers import (
            MAXIMUM_COUNT_CATS,  # Maximum number of columns for count merge strategy
        )

        ids = [1, 2]
        ctxs = [1, 2]
        event_name = "TestEvent"
        predtimes = [
            "2024-01-01 01:00:00",
            "2024-01-01 01:00:00",
        ]

        predictions = create_prediction_table(ids, ctxs, predtimes)
        events_list = [
            i for i in range(1, MAXIMUM_COUNT_CATS + 6) for _ in range(i)
        ]  # [1,2,2,3,3,3,...] - ensure correct order
        event_times = pd.to_datetime(["2024-01-01 01:00:00"] * (len(events_list)))

        events = create_event_table(
            [1] * (len(events_list)),
            list(range(1, len(events_list) + 1)),
            event_name,
            event_times=event_times,
            event_values=events_list,
        )

        expected_vals = list(range(MAXIMUM_COUNT_CATS + 5, 5, -1))[::-1]
        expected = pd.DataFrame({undertest.event_value_count("TestEvent", str(x)): [x, 0] for x in expected_vals})

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, event_name, ["Id"], merge_strategy="count"
        )

        actual = actual.sort_values(by=["Id", "CtxId", "PredictTime"]).reset_index(drop=True)
        pdt.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)


class TestMergeAsofOnCodes:
    @staticmethod
    def frames(key_dtype="object"):
        times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 06:00", "2024-01-02 00:00", "2024-01-03 00:00"])
        predictions = pd.DataFrame(
            {
                "Id": pd.Series(["a", "b", None, "a"], dtype=key_dtype),
                "Ctx": [1, 1, 1, 2],
                "PredictTime": times,
                "Score": [0.1, 0.2, 0.3, 0.4],
            }
        )
        events = pd.DataFrame(
            {
                "Id": pd.Series(["a", "b", "zzz", None, "a"], dtype=key_dtype),
                "Ctx": [1, 1, 1, 1, 2],
                "Event_Value": [1.0, 4.0, 2.0, 3.0, 5.0],
                "Event_Time": pd.to_datetime(
                    ["2024-01-01 03:00", "2024-01-01 07:00", "2024-01-02 00:30", "2024-01-02 01:00", "2024-01-04"],
                    format="ISO8601",
                ),
            }
        )
        return predictions, events

    @pytest.mark.parametrize("direction", ["forward", "nearest"])
    @pytest.mark.parametrize("key_dtype", ["object", "category"])
    @pytest.mark.parametrize("cached", [True, False])
    def test_matches_merge_asof(self, direction, key_dtype, cached):
        predictions, events = self.frames(key_dtype)
        pks = ["Id", "Ctx"]
        expected = pd.merge_asof(
            predictions.astype({"Id": object}),
            events.astype({"Id": object}),
            left_on="PredictTime",
            right_on="Event_Time",
            by=pks,
            direction=direction,
        )

        key_codes = undertest.factorize_keys(predictions, events, pks) if cached else None
        actual = undertest._merge_asof_on_codes(
            predictions,
            events,
            pks,
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy=direction,
            key_codes=key_codes,
        )

        pdt.assert_frame_equal(actual.astype({"Id": object}), expected)

    def test_missing_keys_match_but_unknown_keys_do_not(self):
        predictions, events = self.frames()
        pks = ["Id", "Ctx"]
        actual = undertest._merge_asof_on_codes(
            predictions,
            events,
            pks,
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy="forward",
            key_codes=undertest.factorize_keys(predictions, events, pks),
        )
        # row 2 has a missing Id: matches the event with a missing Id, never the "zzz" event
        assert actual.loc[2, "Event_Value"] == 3.0

    def test_ignores_codes_for_other_events(self):
        predictions, events = self.frames()
        pks = ["Id", "Ctx"]
        key_codes = undertest.factorize_keys(predictions, events.iloc[:2], pks)
        expected = pd.merge_asof(
            predictions, events, left_on="PredictTime", right_on="Event_Time", by=pks, direction="forward"
        )

        actual = undertest._merge_asof_on_codes(
            predictions,
            events,
            pks,
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy="forward",
            key_codes=key_codes,
        )

        pdt.assert_frame_equal(actual, expected)

    def test_ignores_codes_for_duplicate_prediction_labels(self):
        # sorting by time swaps the rows, but the index still equals the encoded one
        times = pd.to_datetime(["2024-01-01 05:00", "2024-01-01 00:00"])
        predictions = pd.DataFrame({"Id": ["a", "b"], "PredictTime": times}, index=[0, 0])
        events = pd.DataFrame(
            {
                "Id": ["a", "b"],
                "Type": ["A", "A"],
                "Time": pd.to_datetime(["2024-01-01 06:00", "2024-01-01 01:00"]),
                "Value": [10.0, 20.0],
            }
        )
        key_codes = undertest.factorize_keys(predictions, events, ["Id"])

        actual = undertest.merge_windowed_event(predictions, "PredictTime", events, "A", ["Id"], key_codes=key_codes)

        assert actual[["Id", "A_Value"]].values.tolist() == [["b", 20.0], ["a", 10.0]]

    def test_ignores_codes_for_duplicate_event_labels(self):
        predictions, events = self.frames()
        events.index = [0, 1, 0, 1, 2]  # as after concatenating events from several sources
        pks = ["Id", "Ctx"]
        key_codes = undertest.factorize_keys(predictions, events, pks)
        right = events.iloc[1:]
        expected = pd.merge_asof(
            predictions, right, left_on="PredictTime", right_on="Event_Time", by=pks, direction="forward"
        )

        actual = undertest._merge_asof_on_codes(
            predictions,
            right,
            pks,
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy="forward",
            key_codes=key_codes,
        )

        pdt.assert_frame_equal(actual, expected)

    def test_keeps_timezones(self):
        predictions, events = self.frames()
        predictions["PredictTime"] = predictions["PredictTime"].dt.tz_localize("UTC")
        events["Event_Time"] = events["Event_Time"].dt.tz_localize("UTC")
        pks = ["Id", "Ctx"]
        expected = pd.merge_asof(
            predictions, events, left_on="PredictTime", right_on="Event_Time", by=pks, direction="forward"
        )

        actual = undertest._merge_asof_on_codes(
            predictions,
            events,
            pks,
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy="forward",
        )

        pdt.assert_frame_equal(actual, expected)

    def test_does_not_modify_input(self):
        predictions, events = self.frames()
        before = predictions.copy()
        _ = undertest._merge_asof_on_codes(
            predictions,
            events,
            ["Id", "Ctx"],
            ["Event_Value", "Event_Time"],
            pred_ref="PredictTime",
            event_ref="Event_Time",
            merge_strategy="forward",
        )
        pdt.assert_frame_equal(predictions, before)

    def test_object_and_string_keys_merge(self):
        # pandas 3 reads strings as str while dictionary casts can leave object; merge_asof rejects the mix
        predictions = create_prediction_table([1, 2], [1], ["2024-02-01 01:00:00", "2024-02-01 02:00:00"])
        predictions["Id"] = predictions["Id"].astype(object)
        events = create_event_table([1, 2], [1], "TestEvent", event_values=[1, 0], event_times=[DEFAULT_TIME] * 2)
        events["Id"] = events["Id"].astype("string")

        actual = undertest.merge_windowed_event(predictions, "PredictTime", events, "TestEvent", ["Id", "CtxId"])

        assert actual[undertest.event_value("TestEvent")].tolist() == [1, 0]

    @pytest.mark.parametrize(
        "event_keys",
        [pd.Categorical([2**53 + 1, None]), pd.Series([2**53 + 1, None], dtype="Int64")],
        ids=["categorical", "nullable"],
    )
    def test_large_int_keys_stay_distinct_with_other_key_dtypes(self, event_keys):
        # concatenating these with int64 gives floats, where 2**53 + 1 == 2**53
        predictions = pd.DataFrame({"Id": pd.Series([2**53, 2**53 + 1], dtype="int64")})
        events = pd.DataFrame({"Id": event_keys})

        pred_codes, event_codes = undertest._encode_keys(predictions, events, ["Id"])

        assert pred_codes[0] != pred_codes[1]
        assert pred_codes[1] == event_codes[0]
        assert event_codes[1] not in pred_codes

    def test_existing_event_column_uses_merge_asof(self):
        predictions, events = self.frames()
        predictions["Event_Value"] = 0.0

        assert not undertest._can_merge_on_codes(predictions, events, ["Id", "Ctx"], ["Event_Value", "Event_Time"])

    @pytest.mark.parametrize("event_key_dtype", ["object", "string"])
    def test_existing_event_column_with_other_string_dtype_merges(self, event_key_dtype):
        predictions, events = self.frames()
        predictions["Id"] = predictions["Id"].fillna("c").astype(_arrow_string_dtype())
        predictions["Event_Value"] = 0.0
        events["Id"] = events["Id"].fillna("c").astype(event_key_dtype)
        expected = pd.merge_asof(
            predictions.astype({"Id": object}),
            events.astype({"Id": object}),
            left_on="PredictTime",
            right_on="Event_Time",
            by=["Id", "Ctx"],
            direction="forward",
        )

        actual = undertest._merge_with_strategy(
            predictions, events, ["Id", "Ctx"], pred_ref="PredictTime", event_ref="Event_Time"
        )

        assert actual["Id"].dtype == predictions["Id"].dtype
        pdt.assert_frame_equal(actual.astype({"Id": object}), expected)

    def test_match_string_keys_keeps_non_string_values(self):
        # casting object ints to strings would match 1 with "1", which the integer-code merge does not
        predictions = pd.DataFrame({"Id": pd.Series(["1", "2"], dtype=_arrow_string_dtype())})
        events = pd.DataFrame({"Id": pd.Series([1, 2], dtype=object)})

        actual = undertest._match_string_keys(predictions, events, ["Id"])

        assert actual["Id"].tolist() == [1, 2]

    @pytest.mark.parametrize("strategy", ["first", "last", "count"])
    def test_merges_keep_the_predictions_key_dtype(self, strategy):
        predictions = create_prediction_table([1, 2], [1], ["2024-02-01 01:00:00", "2024-02-01 02:00:00"])
        predictions["Id"] = predictions["Id"].astype(_arrow_string_dtype())
        events = create_event_table([1, 2], [1], "TestEvent", event_values=[1, 0], event_times=[DEFAULT_TIME] * 2)
        events["Id"] = events["Id"].astype(object)

        actual = undertest.merge_windowed_event(
            predictions, "PredictTime", events, "TestEvent", ["Id", "CtxId"], merge_strategy=strategy
        )

        assert actual["Id"].dtype == _arrow_string_dtype()
        assert actual["Id"].tolist() == ["1", "2"]

    def test_mismatched_key_kinds_use_merge_asof(self):
        predictions, events = self.frames()
        events["Ctx"] = events["Ctx"].astype(str)

        assert not undertest._can_merge_on_codes(predictions, events, ["Id", "Ctx"], ["Event_Value", "Event_Time"])
