"""Mapping of interactions to preference signals (section 4.2).

Two representations are used on purpose:
  * long-term profile:  f(r) = (r - 3) / 2           (keeps rating intensity)
  * session state:      E(r) in {-1, 0, +1}          (robust, discrete)
"""

from __future__ import annotations

from src.recommendation.config import SignalConfig

EVENT_TYPES = ("RATING", "VIEW", "CLICK", "LIKE", "DISLIKE")

# Events that mean the user has consumed or judged the movie: such movies are
# excluded from future recommendations. CLICK is a browsing signal only.
EXCLUDING_EVENTS = frozenset({"RATING", "VIEW", "LIKE", "DISLIKE"})


def long_term_signal(event_type: str, rating: float | None, cfg: SignalConfig) -> float:
    if event_type == "RATING":
        if rating is None:
            raise ValueError("RATING events require a rating")
        return max(-1.0, min(1.0, (float(rating) - 3.0) / 2.0))
    if event_type == "LIKE":
        return cfg.like_signal
    if event_type == "DISLIKE":
        return cfg.dislike_signal
    if event_type == "VIEW":
        return cfg.view_long_term
    if event_type == "CLICK":
        return cfg.click_long_term
    raise ValueError(f"Unknown event type: {event_type}")


def session_signal(event_type: str, rating: float | None, cfg: SignalConfig) -> float:
    if event_type == "RATING":
        if rating is None:
            raise ValueError("RATING events require a rating")
        r = float(rating)
        if r >= cfg.positive_threshold:
            return 1.0
        if r <= cfg.negative_threshold:
            return -1.0
        return 0.0
    if event_type == "LIKE":
        return 1.0
    if event_type == "DISLIKE":
        return -1.0
    if event_type == "VIEW":
        return cfg.view_session
    if event_type == "CLICK":
        return cfg.click_session
    raise ValueError(f"Unknown event type: {event_type}")


def is_positive(session_value: float) -> bool:
    """A strong positive signal (counts towards the refresh trigger)."""
    return session_value >= 1.0
