from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import pytest

from src.core.engine import SentimentEngine
from src.core.preprocess import clean
from src.streaming.aggregator import SlidingWindowAggregator
from src.streaming.connectors import ReplayConnector
from src.streaming.filters import FloodFilter
from src.streaming.pipeline import StreamPipeline, prepare_text_for_russian_scoring
from src.streaming.schemas import (
    AggregatorConfig,
    FloodFilterConfig,
    ScoredStreamMessage,
    SentimentLabel,
    SpikeDetectorConfig,
    StreamMessage,
    StreamScoringConfig,
    TimelinePoint,
)
from src.streaming.spike_detector import SpikeDetector

BASE_TS = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def _ts(offset_sec: float) -> datetime:
    return BASE_TS + timedelta(seconds=offset_sec)


def _raw_msg(
    text: str,
    offset_sec: float,
    author: Optional[str] = "viewer1",
    source: str = "replay",
) -> StreamMessage:
    return StreamMessage(
        text=text,
        timestamp=_ts(offset_sec),
        author=author,
        source=source,
        offset_sec=offset_sec,
    )


def _scored_msg(
    offset_sec: float,
    label: SentimentLabel = "neutral",
    sentiment_score: float = 0.0,
    triggers: Optional[List[str]] = None,
    text: str = "сообщение",
    author: Optional[str] = "viewer1",
) -> ScoredStreamMessage:
    probs: Dict[str, float] = {"positive": 0.1, "neutral": 0.8, "negative": 0.1}
    if label == "positive":
        probs = {"positive": 0.85, "neutral": 0.1, "negative": 0.05}
    elif label == "negative":
        probs = {"positive": 0.05, "neutral": 0.1, "negative": 0.85}

    return ScoredStreamMessage(
        text=text,
        clean_text=text,
        label=label,
        confidence=probs[label],
        probabilities=probs,
        sentiment_score=sentiment_score,
        triggers=triggers or [],
        timestamp=_ts(offset_sec),
        author=author,
        source="replay",
        offset_sec=offset_sec,
        latency_ms=1.0,
    )


def _timeline_point(
    offset_sec: float,
    window_seconds: float = 10.0,
    message_count: int = 10,
    sentiment_index: float = 0.0,
    top_triggers: Optional[List[str]] = None,
) -> TimelinePoint:
    end = _ts(offset_sec)
    start = end - timedelta(seconds=window_seconds)
    return TimelinePoint(
        window_start=start,
        window_end=end,
        window_seconds=window_seconds,
        message_count=message_count,
        messages_per_sec=round(message_count / window_seconds, 4),
        sentiment_index=sentiment_index,
        positive_ratio=0.5 if sentiment_index > 0 else 0.1,
        neutral_ratio=0.4,
        negative_ratio=0.5 if sentiment_index < 0 else 0.1,
        counts={"positive": 1, "neutral": max(0, message_count - 2), "negative": 1},
        top_triggers=top_triggers or [],
    )


# ---------------------------------------------------------------------------
# Preprocess preservation (docs/handoff.md §3)
# ---------------------------------------------------------------------------


def test_preprocess_preserves_elongated_letters_in_both_profiles():
    text = "Огоооонь просто сууупер"
    cleaned_nb = clean(text, profile="nb_default")
    cleaned_min = clean(text, profile="minimal")

    assert "оооо" in cleaned_nb
    assert "ууу" in cleaned_nb
    assert cleaned_min == text


# ---------------------------------------------------------------------------
# FloodFilter
# ---------------------------------------------------------------------------


def test_flood_filter_short_and_non_mutation():
    flt = FloodFilter(FloodFilterConfig(min_text_length=3))
    elongated = "Огоооонь просто сууупер"
    msgs = [
        _raw_msg("ок", 0.0, author="a1"),
        _raw_msg("  я ", 1.0, author="a2"),
        _raw_msg(elongated, 2.0, author="a3"),
    ]

    result = flt.filter_batch(msgs)

    assert len(result.accepted) == 1
    assert result.accepted[0].text == elongated
    assert result.dropped_count == 2
    assert result.dropped_reasons == {"too_short": 2}


def test_flood_filter_author_flood_window_and_recovery():
    flt = FloodFilter(
        FloodFilterConfig(
            min_text_length=2,
            dedup_window_sec=5.0,
            max_messages_per_author_window=2,
            max_identical_global=10,
        )
    )

    msgs = [
        _raw_msg("первое сообщение", 0.0, author="spammer"),
        _raw_msg("второе сообщение", 2.0, author="spammer"),
        _raw_msg("третье сообщение", 4.0, author="spammer"),  # dropped (2 in (t-5, t])
        _raw_msg("четвёртое сообщение", 5.5, author="spammer"),  # 0.0 expired (>5s), 2.0 still in window -> 2nd allowed? No, 2.0 is still in (0.5, 5.5], only 1 prior accepted -> allowed!
        _raw_msg("чужое сообщение", 4.0, author="other"),
        _raw_msg("аноним 1", 4.1, author=None),
        _raw_msg("аноним 2", 4.2, author=None),
        _raw_msg("аноним 3", 4.3, author=None),
    ]

    result = flt.filter_batch(msgs)

    accepted_texts = [m.text for m in result.accepted]
    assert "первое сообщение" in accepted_texts
    assert "второе сообщение" in accepted_texts
    assert "третье сообщение" not in accepted_texts
    assert "четвёртое сообщение" in accepted_texts
    assert "чужое сообщение" in accepted_texts
    assert {"аноним 1", "аноним 2", "аноним 3"}.issubset(set(accepted_texts))
    assert result.dropped_reasons == {"author_flood": 1}


def test_flood_filter_global_duplicate_flood_and_collapse_option():
    flt = FloodFilter(
        FloodFilterConfig(
            min_text_length=2,
            dedup_window_sec=5.0,
            max_identical_global=2,
            max_messages_per_author_window=10,
            collapse_repeated_chars_for_dedup=True,
        )
    )

    msgs = [
        _raw_msg("Огооооонь!!", 1.0, author="u1"),
        _raw_msg("  огооонь!! ", 2.0, author="u2"),
        _raw_msg("ОГОООНЬ!!", 3.0, author="u3"),  # dropped as 3rd identical global
        _raw_msg("Огоооонь!!", 7.5, author="u4"),  # t=1.0 & t=2.0 expired (>5s) -> accepted
    ]

    result = flt.filter_batch(msgs)

    assert len(result.accepted) == 3
    assert result.accepted[0].text == "Огооооонь!!"
    assert result.accepted[1].text == "  огооонь!! "
    assert result.accepted[2].text == "Огоооонь!!"
    assert result.dropped_count == 1
    assert result.dropped_reasons == {"duplicate_flood": 1}

    # When collapse_repeated_chars_for_dedup=False, different repeat counts are distinct keys
    flt_no_collapse = FloodFilter(
        FloodFilterConfig(
            dedup_window_sec=5.0,
            max_identical_global=1,
            collapse_repeated_chars_for_dedup=False,
        )
    )
    res_no_collapse = flt_no_collapse.filter_batch(
        [
            _raw_msg("огооонь", 1.0, author="u1"),
            _raw_msg("огоооонь", 2.0, author="u2"),
        ]
    )
    assert len(res_no_collapse.accepted) == 2
    assert res_no_collapse.dropped_count == 0


def test_flood_filter_out_of_order_and_watermark_safety():
    flt = FloodFilter(
        FloodFilterConfig(
            min_text_length=2,
            dedup_window_sec=5.0,
            max_identical_global=2,
            max_messages_per_author_window=2,
        )
    )

    # Intra-batch out-of-order: t=20 appears first, followed by earlier messages at t=1..3
    batch1 = [
        _raw_msg("позднее сообщение", 20.0, author="late_user"),
        _raw_msg("ранний спам", 1.0, author="u1"),
        _raw_msg("ранний спам", 2.0, author="u2"),
        _raw_msg("ранний спам", 3.0, author="u3"),
    ]
    res1 = flt.filter_batch(batch1)
    assert [m.offset_sec for m in res1.accepted] == [1.0, 2.0, 20.0]
    assert res1.dropped_reasons == {"duplicate_flood": 1}

    # Cross-batch late message after watermark advanced to t=20 must not crash or regress watermark
    batch2 = [
        _raw_msg("запоздавшее", 2.5, author="u4"),
        _raw_msg("новое после паузы", 22.0, author="late_user"),
        _raw_msg("ещё одно новое", 23.0, author="late_user"),
        _raw_msg("третье у late_user", 24.0, author="late_user"),
    ]
    res2 = flt.filter_batch(batch2)
    assert [m.offset_sec for m in res2.accepted] == [2.5, 22.0]
    assert res2.dropped_reasons == {"author_flood": 2}


def test_flood_filter_disabled_mode():
    flt = FloodFilter(FloodFilterConfig(enabled=False, min_text_length=5, max_identical_global=1))
    msgs = [
        _raw_msg("a", 0.0, author="u1"),
        _raw_msg("a", 0.1, author="u1"),
        _raw_msg("a", 0.2, author="u1"),
    ]
    result = flt.filter_batch(msgs)
    assert len(result.accepted) == 3
    assert result.dropped_count == 0
    assert result.dropped_reasons == {}


# ---------------------------------------------------------------------------
# SlidingWindowAggregator
# ---------------------------------------------------------------------------


def test_aggregator_window_boundaries_and_metrics():
    agg = SlidingWindowAggregator(
        AggregatorConfig(window_seconds=10.0, step_seconds=5.0, top_triggers_limit=2)
    )
    # Window at window_end=20.0 covers (10.0, 20.0]
    agg.add_messages(
        [
            _scored_msg(10.0, label="negative", sentiment_score=-1.0, triggers=["игнор"]),  # excluded (== window_start)
            _scored_msg(10.001, label="positive", sentiment_score=1.0, triggers=["кайф", "топ"]),
            _scored_msg(15.0, label="positive", sentiment_score=0.5, triggers=["топ", "супер"]),
            _scored_msg(20.0, label="neutral", sentiment_score=0.0, triggers=["кайф"]),  # included (== window_end)
            _scored_msg(20.1, label="negative", sentiment_score=-1.0, triggers=["баг"]),  # excluded (> window_end)
        ]
    )

    point = agg.compute_point(_ts(20.0))

    assert point.window_start == _ts(10.0)
    assert point.window_end == _ts(20.0)
    assert point.message_count == 3
    assert point.messages_per_sec == pytest.approx(0.3, abs=1e-4)
    assert point.sentiment_index == pytest.approx(0.5, abs=1e-4)
    assert point.counts == {"positive": 2, "neutral": 1, "negative": 0}
    assert point.positive_ratio == pytest.approx(2 / 3, abs=1e-4)
    assert point.neutral_ratio == pytest.approx(1 / 3, abs=1e-4)
    assert point.negative_ratio == pytest.approx(0.0, abs=1e-4)
    # Deterministic top_triggers: 'кайф' (2) and 'топ' (2) beat 'супер' (1), sorted alphabetically
    assert point.top_triggers == ["кайф", "топ"]

    empty_point = agg.compute_point(_ts(5.0))
    assert empty_point.message_count == 0
    assert empty_point.messages_per_sec == 0.0
    assert empty_point.sentiment_index == 0.0
    assert empty_point.top_triggers == []


def test_aggregator_out_of_order_matches_in_order():
    cfg = AggregatorConfig(window_seconds=10.0, step_seconds=5.0)
    in_order_agg = SlidingWindowAggregator(cfg)
    out_of_order_agg = SlidingWindowAggregator(cfg)

    msgs = [
        _scored_msg(0.0, label="neutral", sentiment_score=0.0, triggers=["норм"]),
        _scored_msg(4.0, label="positive", sentiment_score=0.8, triggers=["класс"]),
        _scored_msg(7.0, label="negative", sentiment_score=-0.6, triggers=["лаг"]),
        _scored_msg(12.0, label="positive", sentiment_score=1.0, triggers=["супер"]),
    ]

    in_order_agg.add_messages(msgs)
    out_of_order_agg.add_messages([msgs[3], msgs[1], msgs[0], msgs[2]])

    assert in_order_agg.build_timeline() == out_of_order_agg.build_timeline()


def test_aggregator_max_history_eviction_keeps_newest():
    agg = SlidingWindowAggregator(
        AggregatorConfig(window_seconds=60.0, step_seconds=10.0, max_history_messages=100)
    )
    # Add 150 messages in reversed order so out-of-order insertion + eviction are both exercised
    msgs = [
        _scored_msg(float(i), label="positive", sentiment_score=1.0)
        for i in range(149, -1, -1)
    ]
    agg.add_messages(msgs)

    # Newest 100 messages have offsets 50..149; offsets 0..49 must have been evicted
    point_old = agg.compute_point(_ts(49.0))
    point_boundary = agg.compute_point(_ts(50.0))
    point_new = agg.compute_point(_ts(149.0))

    assert point_old.message_count == 0
    assert point_boundary.message_count == 1
    # Window (89, 149] has 60 messages (90..149)
    assert point_new.message_count == 60


def test_aggregator_build_timeline_grid_and_edge_cases():
    agg = SlidingWindowAggregator(AggregatorConfig(window_seconds=10.0, step_seconds=5.0))
    assert agg.build_timeline() == []

    agg.add_messages(
        [
            _scored_msg(0.0, label="neutral", sentiment_score=0.0),
            _scored_msg(12.0, label="positive", sentiment_score=1.0),
        ]
    )

    timeline = agg.build_timeline()
    offsets = [(p.window_end - BASE_TS).total_seconds() for p in timeline]
    assert offsets == [0.0, 5.0, 10.0, 12.0]
    assert agg.build_timeline(start=_ts(10.0), end=_ts(5.0)) == []


# ---------------------------------------------------------------------------
# SpikeDetector
# ---------------------------------------------------------------------------


def test_spike_detector_cold_start_and_flat_baseline_no_false_triggers():
    detector = SpikeDetector(
        SpikeDetectorConfig(
            baseline_points=6,
            min_baseline_points=4,
            min_messages_in_window=5,
            cooldown_seconds=10.0,
        )
    )

    # Cold start: fewer than 4 prior baseline points -> even huge surge must not trigger
    cold_timeline = [
        _timeline_point(0.0, message_count=5, sentiment_index=0.0),
        _timeline_point(5.0, message_count=5, sentiment_index=0.0),
        _timeline_point(10.0, message_count=50, sentiment_index=0.95),
    ]
    assert detector.detect(cold_timeline) == []

    # Flat baseline with 10 steady points -> no false triggers
    flat_timeline = [
        _timeline_point(i * 5.0, message_count=10, sentiment_index=0.05)
        for i in range(10)
    ]
    assert detector.detect(flat_timeline) == []


def test_spike_detector_detects_positive_negative_and_volume_surges():
    detector = SpikeDetector(
        SpikeDetectorConfig(
            baseline_points=6,
            min_baseline_points=4,
            min_messages_in_window=5,
            cooldown_seconds=10.0,
        )
    )

    # 1. Positive surge (rate spike + positive sentiment shift)
    pos_timeline = [
        _timeline_point(i * 5.0, message_count=10, sentiment_index=0.0)
        for i in range(5)
    ] + [
        _timeline_point(25.0, message_count=30, sentiment_index=0.75, top_triggers=["огонь"])
    ]
    pos_events = detector.detect(pos_timeline)
    assert len(pos_events) == 1
    assert pos_events[0].kind == "positive_surge"
    assert pos_events[0].timestamp == _ts(25.0)
    assert pos_events[0].triggers == ["огонь"]

    # 2. Negative surge (strong negative shift even with moderate message count)
    neg_timeline = [
        _timeline_point(i * 5.0, message_count=10, sentiment_index=0.1)
        for i in range(5)
    ] + [
        _timeline_point(25.0, message_count=25, sentiment_index=-0.7, top_triggers=["лаг"])
    ]
    neg_events = detector.detect(neg_timeline)
    assert len(neg_events) == 1
    assert neg_events[0].kind == "negative_surge"
    assert neg_events[0].timestamp == _ts(25.0)

    # 3. Volume surge (high rate spike with neutral sentiment -> no sentiment shift)
    vol_timeline = [
        _timeline_point(i * 5.0, message_count=10, sentiment_index=0.0)
        for i in range(5)
    ] + [
        _timeline_point(25.0, message_count=30, sentiment_index=0.05, top_triggers=["чат"])
    ]
    vol_events = detector.detect(vol_timeline)
    assert len(vol_events) == 1
    assert vol_events[0].kind == "volume_surge"
    assert vol_events[0].timestamp == _ts(25.0)


def test_spike_detector_cooldown_and_determinism():
    detector = SpikeDetector(
        SpikeDetectorConfig(
            baseline_points=6,
            min_baseline_points=4,
            min_messages_in_window=5,
            cooldown_seconds=15.0,
        )
    )

    timeline = [
        _timeline_point(0.0, message_count=10, sentiment_index=0.0),
        _timeline_point(5.0, message_count=10, sentiment_index=0.0),
        _timeline_point(10.0, message_count=10, sentiment_index=0.0),
        _timeline_point(15.0, message_count=10, sentiment_index=0.0),
        # First positive surge at t=20
        _timeline_point(20.0, message_count=35, sentiment_index=0.8),
        # Within cooldown (<15s) at t=25 -> suppressed
        _timeline_point(25.0, message_count=45, sentiment_index=0.9),
        # Back to calm baseline so next surge exceeds baseline
        _timeline_point(30.0, message_count=10, sentiment_index=0.0),
        _timeline_point(35.0, message_count=10, sentiment_index=0.0),
        _timeline_point(40.0, message_count=10, sentiment_index=0.0),
        # At t=45 (25s after t=20 >= 15s cooldown) -> triggers again
        _timeline_point(45.0, message_count=50, sentiment_index=0.85),
    ]

    first_run = detector.detect(timeline)
    second_run = detector.detect(timeline)

    assert first_run == second_run
    assert [e.timestamp for e in first_run] == [_ts(20.0), _ts(45.0)]
    assert all(e.kind == "positive_surge" for e in first_run)


# ---------------------------------------------------------------------------
# StreamPipeline (end-to-end integration)
# ---------------------------------------------------------------------------


def test_stream_pipeline_ingest_cumulative_summary_and_reset(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    pipeline = StreamPipeline(
        engine=engine,
        filter_config=FloodFilterConfig(min_text_length=2, max_identical_global=2),
        aggregator_config=AggregatorConfig(window_seconds=10.0, step_seconds=5.0),
        recent_limit=3,
    )

    # Empty ingest returns zeroed snapshot without advancing counters
    empty_snap = pipeline.ingest([])
    assert empty_snap.summary.total_received == 0
    assert empty_snap.latest_point is None

    batch1 = [
        _raw_msg("Товар отличный, всё супер!", 0.0, author="u1"),
        _raw_msg("а", 1.0, author="u2"),  # dropped: too_short
        _raw_msg("Обычное сообщение в чате", 5.0, author="u3"),
    ]
    snap1 = pipeline.ingest(batch1)
    assert snap1.summary.total_received == 3
    assert snap1.summary.accepted_count == 2
    assert snap1.summary.filtered_count == 1
    assert snap1.summary.filtered_reasons == {"too_short": 1}
    assert sum(snap1.summary.counts.values()) == 2
    assert len(snap1.recent_messages) == 2

    batch2 = [
        _raw_msg("Полный ужас, качество отвратительное!", 8.0, author="u4"),
        _raw_msg("Очень круто, мне понравилось!", 10.0, author="u5"),
    ]
    snap2 = pipeline.ingest(batch2)
    assert snap2.summary.total_received == 5
    assert snap2.summary.accepted_count == 4
    assert snap2.summary.filtered_count == 1
    assert sum(snap2.summary.counts.values()) == 4
    assert len(snap2.recent_messages) == 3  # bounded by recent_limit=3
    assert snap2.latest_point is not None
    assert snap2.summary.peak_messages_per_sec >= snap2.summary.latest_messages_per_sec

    pipeline.reset()
    reset_snap = pipeline.snapshot()
    assert reset_snap.summary.total_received == 0
    assert reset_snap.summary.accepted_count == 0
    assert reset_snap.summary.filtered_count == 0
    assert reset_snap.summary.filtered_reasons == {}
    assert reset_snap.summary.counts == {"positive": 0, "neutral": 0, "negative": 0}
    assert reset_snap.timeline == []
    assert reset_snap.spikes == []
    assert reset_snap.recent_messages == []


def test_stream_pipeline_step_with_replay_connector(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    pipeline = StreamPipeline(engine=engine)

    now = [100.0]
    connector = ReplayConnector(
        log_path=ReplayConnector.DEFAULT_DEMO_LOG_PATH,
        speed=1.0,
        clock=lambda: now[0],
    )
    connector.connect()
    try:
        # At t=0 only offset_sec <= 0.0 is emitted
        snap0 = pipeline.step(connector, max_messages=50)
        assert snap0.summary.total_received == 1

        # Advance clock slightly where no new message exists -> snapshot unchanged
        now[0] = 100.5
        snap_idle = pipeline.step(connector, max_messages=50)
        assert snap_idle.summary.total_received == 1

        # Advance clock past several messages
        now[0] = 110.0
        snap1 = pipeline.step(connector, max_messages=50)
        assert snap1.summary.total_received > 1
        assert snap1.latest_point is not None
    finally:
        connector.close()


def test_stream_pipeline_analyze_demo_log_deterministic(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    pipeline = StreamPipeline(engine=engine, recent_limit=25)

    snap1 = pipeline.analyze_log(ReplayConnector.DEFAULT_DEMO_LOG_PATH)
    snap2 = pipeline.analyze_log(ReplayConnector.DEFAULT_DEMO_LOG_PATH)

    assert snap1.summary == snap2.summary
    assert snap1.timeline == snap2.timeline
    assert snap1.spikes == snap2.spikes

    assert snap1.summary.total_received > 0
    assert snap1.summary.accepted_count > 0
    assert snap1.summary.filtered_count >= 1
    assert len(snap1.recent_messages) <= 25

    spike_kinds = {event.kind for event in snap1.spikes}
    assert "positive_surge" in spike_kinds
    assert "negative_surge" in spike_kinds


# ---------------------------------------------------------------------------
# English emote filtering, confidence threshold & full raw log recording
# ---------------------------------------------------------------------------


def test_prepare_text_for_russian_scoring_strips_latin_without_breaking_cyrillic():
    assert prepare_text_for_russian_scoring("KEKW PogChamp 4Head LUL") == ("", False)
    assert prepare_text_for_russian_scoring("😂🔥👍") == ("😂🔥👍", False)
    assert prepare_text_for_russian_scoring("отличный стрим KEKW PogChamp") == (
        "отличный стрим",
        True,
    )
    assert prepare_text_for_russian_scoring("https://twitch.tv/demo @user супер 5") == (
        "супер 5",
        True,
    )
    assert prepare_text_for_russian_scoring("KEKW", strip_latin=False) == ("KEKW", True)


def test_stream_pipeline_filters_english_emotes_applies_threshold_and_records_intact_logs(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    log_file = tmp_path / "logs" / "live_chat.jsonl"
    pipeline = StreamPipeline(
        engine=engine,
        filter_config=FloodFilterConfig(min_text_length=2, max_identical_global=1),
        scoring_config=StreamScoringConfig(ignore_latin_tokens=True, min_confidence=0.60),
    )

    batch = [
        _raw_msg("KEKW", 0.0, author="viewer1", source="twitch"),
        _raw_msg("PogChamp LUL", 1.0, author="viewer2", source="twitch"),
        _raw_msg("😂🔥", 2.0, author="viewer3", source="twitch"),
        _raw_msg("отличный стрим KEKW", 3.0, author="viewer4", source="twitch"),
        _raw_msg("Посмотрим, какие графики выведут на экран.", 4.0, author="viewer5", source="twitch"),
        _raw_msg("KEKW", 4.5, author="viewer6", source="twitch"),  # dropped by FloodFilter, MUST stay in raw log!
    ]

    snap = pipeline.ingest(batch)

    assert snap.summary.total_received == 6
    assert snap.summary.accepted_count == 5
    assert snap.summary.filtered_count == 1
    assert snap.summary.recorded_count == 6
    assert snap.summary.non_russian_count == 3
    assert snap.summary.low_confidence_count == 1

    by_text = {m.text: m for m in snap.recent_messages}
    # Pure English emotes & emoji-only messages are neutral (never misclassified as negative 33%)
    for emote_text in ("KEKW", "PogChamp LUL", "😂🔥"):
        assert by_text[emote_text].label == "neutral"
        assert by_text[emote_text].sentiment_score == 0.0
        assert by_text[emote_text].scoring_note == "non_russian"

    # Mixed message preserves intact original text while scoring Russian portion
    assert by_text["отличный стрим KEKW"].label == "positive"
    assert by_text["отличный стрим KEKW"].clean_text != ""
    assert by_text["отличный стрим KEKW"].scoring_note is None

    # Low-confidence Russian message falls back cleanly to neutral
    assert by_text["Посмотрим, какие графики выведут на экран."].label == "neutral"
    assert by_text["Посмотрим, какие графики выведут на экран."].sentiment_score == 0.0
    assert by_text["Посмотрим, какие графики выведут на экран."].scoring_note == "low_confidence"

    # Enable autosave mid-session and verify backfill writes ALL 6 raw untouched messages
    pipeline.set_log_path(log_file, backfill_existing=True)
    assert log_file.is_file()

    # Ingest one more message after enabling log_path
    pipeline.ingest([_raw_msg("Ужасный звук, ничего не слышно!", 5.0, author="viewer7", source="twitch")])
    assert len(pipeline.get_recorded_messages()) == 7

    # Reload saved JSONL via ReplayConnector and verify exact raw texts survived untouched
    replayed = ReplayConnector(log_path=log_file).read_all()
    assert [m.text for m in replayed] == [m.text for m in batch] + [
        "Ужасный звук, ничего не слышно!"
    ]

    csv_text = pipeline.export_scored_csv().decode("utf-8-sig")
    assert "отличный стрим KEKW" in csv_text
    assert "non_russian" in csv_text
    assert "low_confidence" in csv_text


def test_stream_pipeline_exclude_non_russian_from_sentiment_keeps_velocity(tmp_path):
    engine = SentimentEngine(feedback_path=tmp_path / "feedback.csv")
    pipeline = StreamPipeline(
        engine=engine,
        scoring_config=StreamScoringConfig(
            ignore_latin_tokens=True,
            min_confidence=0.42,
            non_russian_policy="exclude_from_sentiment",
        ),
    )

    batch = [
        _raw_msg("KEKW", 0.0, author="u1", source="twitch"),
        _raw_msg("PogChamp LUL", 1.0, author="u2", source="twitch"),
        _raw_msg("LULW", 2.0, author="u3", source="twitch"),
        _raw_msg("Товар супер, всё очень понравилось!", 3.0, author="u4", source="twitch"),
        _raw_msg("Отличный стрим, шикарное качество!", 4.0, author="u5", source="twitch"),
    ]
    snap = pipeline.ingest(batch)

    assert snap.summary.accepted_count == 5
    assert snap.summary.non_russian_count == 3
    assert snap.latest_point is not None
    # Velocity counts ALL 5 messages, not just the 2 Russian ones
    assert snap.latest_point.message_count == 5
    assert snap.latest_point.messages_per_sec == pytest.approx(5 / 10.0)
    # Sentiment index reflects ONLY the 2 Russian positive messages without 0.0 dilution
    assert snap.summary.avg_sentiment_index > 0.4
    assert snap.latest_point.sentiment_index > 0.4
    assert snap.latest_point.positive_ratio == pytest.approx(1.0)
    by_text = {m.text: m for m in snap.recent_messages}
    assert by_text["KEKW"].exclude_from_sentiment is True
    assert by_text["Товар супер, всё очень понравилось!"].exclude_from_sentiment is False
