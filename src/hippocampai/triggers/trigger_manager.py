"""Trigger manager for event-driven memory actions."""

import ipaddress
import logging
import math
import os
import re
import socket
import threading
from collections import deque
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from typing import Any, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field

try:
    # The ``regex`` engine takes a per-match timeout, which ``re`` can't. It is
    # already installed with ``transformers``, a core dependency.
    import regex as _bounded_regex
except ImportError:  # pragma: no cover - only without transformers
    _bounded_regex = None

logger = logging.getLogger(__name__)


def validate_webhook_url(url: str, allow_private: Optional[bool] = None) -> str:
    """Validate a webhook URL and reject SSRF targets by default.

    Allows only explicit HTTP(S) URLs without credentials. Unless private
    webhooks are explicitly opted into via ``allow_private=True`` or
    ``TRIGGER_WEBHOOK_ALLOW_PRIVATE=true``, localhost/loopback/private/link-local/
    reserved/multicast/unspecified IP targets are rejected, including hostnames
    that resolve to them. Redirects and environment proxies are disabled by the
    HTTP client when firing so internal targets cannot be reached via redirect.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Webhook URL must be a non-empty string")
    url = url.strip()
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Webhook URL must be an explicit http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Webhook URL must not contain credentials")

    if allow_private is None:
        allow_private = os.getenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", "false").lower() == "true"
    if allow_private:
        return url

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("Webhook URL must not target localhost or private networks")

    def _reject_forbidden(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError("Webhook URL must not target localhost or private networks")

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("Webhook URL has an invalid port") from exc

    _resolve_safe_destination(hostname, port, allow_private=False)
    return url


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _resolve_safe_destination(hostname: str, port: int, *, allow_private: bool = False) -> str:
    """Resolve *hostname* now and return one vetted IP for connection-time use.

    The connection layer calls this again immediately before TCP connect so a
    DNS answer that changes after registration (rebinding) is rejected instead
    of being silently connected to. TLS still uses the original URL hostname
    for SNI/certificate verification.
    """
    host = (hostname or "").rstrip(".").lower()
    if allow_private:
        return host
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("Webhook URL must not target localhost or private networks")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_forbidden_ip(literal):
            raise ValueError("Webhook URL must not target localhost or private networks")
        return str(literal)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Webhook hostname could not be resolved: {host}") from exc
    if not infos:
        raise ValueError(f"Webhook hostname could not be resolved: {host}")
    vetted: list[str] = []
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if _is_forbidden_ip(address):
            raise ValueError("Webhook URL must not target localhost or private networks")
        vetted.append(str(address))
    return vetted[0]


class _ValidatingSyncBackend:
    """httpcore sync backend validating the resolved IP at connect time.

    The original hostname remains the HTTP origin and TLS SNI/server_hostname;
    only the TCP destination is replaced with the freshly vetted IP.
    """

    def __init__(self, allow_private: bool) -> None:
        from httpcore._backends.sync import SyncBackend

        self._inner = SyncBackend()
        self.allow_private = allow_private

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Any = None,
    ) -> Any:
        destination = _resolve_safe_destination(host, port, allow_private=self.allow_private)
        return self._inner.connect_tcp(
            destination,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def create_validating_webhook_transport(*, allow_private: Optional[bool] = None) -> Any:
    """Build an httpx transport that validates DNS at TCP connection time."""
    import httpx

    if allow_private is None:
        allow_private = os.getenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", "false").lower() == "true"
    transport = httpx.HTTPTransport()
    pool = getattr(transport, "_pool", None)
    if pool is not None and hasattr(pool, "_network_backend"):
        pool._network_backend = _ValidatingSyncBackend(bool(allow_private))
    return transport


class TriggerEvent(str, Enum):
    """Events that can fire triggers."""

    ON_REMEMBER = "on_remember"
    ON_RECALL = "on_recall"
    ON_UPDATE = "on_update"
    ON_DELETE = "on_delete"
    ON_CONFLICT = "on_conflict"
    ON_EXPIRE = "on_expire"
    ON_PROSPECTIVE_TRIGGER = "on_prospective_trigger"


class TriggerAction(str, Enum):
    """Actions a trigger can perform."""

    WEBHOOK = "webhook"
    WEBSOCKET = "websocket"
    LOG = "log"


class TriggerCondition(BaseModel):
    """A single condition for trigger evaluation."""

    field: str  # e.g. "type", "importance", "tags", "text"
    operator: str  # "eq", "gt", "lt", "contains", "matches"
    value: Any


CONDITION_OPERATORS = frozenset({"eq", "gt", "lt", "contains", "matches"})
MAX_PATTERN_LENGTH = 512
# Fires kept per trigger, so one busy trigger can't push out another's history.
MAX_FIRE_HISTORY = 1_000
# Only this much of a field is searched by a "matches" condition.
MAX_MATCH_TEXT = 10_000
# Hard limit on one "matches" search. A search that runs longer counts as no
# match, so one user's pattern can't hold up the worker that runs everyone's
# triggers.
MATCH_TIMEOUT_SECONDS = 0.05
# Per user, so one user can't use up the shared process: triggers they may
# register, and fires kept across all their triggers (oldest dropped first).
MAX_TRIGGERS_PER_USER = 100
MAX_USER_FIRE_HISTORY = 5_000


@lru_cache(maxsize=1024)
def _compile_pattern(pattern: str) -> Any:
    """Compile a "matches" pattern with the bounded engine (cached)."""
    if _bounded_regex is None:
        raise ValueError(
            "'matches' conditions need the 'regex' package, which runs each match with a time limit"
        )
    try:
        return _bounded_regex.compile(pattern)
    except _bounded_regex.error as exc:
        raise ValueError(f"Invalid regular expression: {exc}") from exc


def _bounded_search(pattern: str, text: str) -> bool:
    """Search ``text`` for ``pattern`` within MATCH_TIMEOUT_SECONDS; no match on timeout."""
    try:
        compiled = _compile_pattern(pattern)
    except ValueError:
        return False
    try:
        return compiled.search(text[:MAX_MATCH_TEXT], timeout=MATCH_TIMEOUT_SECONDS) is not None
    except TimeoutError:
        logger.warning(
            "A 'matches' condition took longer than %ss and counts as no match",
            MATCH_TIMEOUT_SECONDS,
        )
        return False


def _as_number(value: Any) -> Optional[float]:
    """``value`` as a finite float, or None if it isn't a number."""
    if value is None or isinstance(value, (bool, list, dict, set, tuple)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def validate_conditions(conditions: list[TriggerCondition]) -> None:
    """Reject conditions that could never be evaluated, at registration time."""
    for condition in conditions:
        if condition.operator not in CONDITION_OPERATORS:
            raise ValueError(
                f"Unknown condition operator {condition.operator!r}; "
                f"expected one of {sorted(CONDITION_OPERATORS)}"
            )
        if condition.operator == "eq" and condition.value is None:
            raise ValueError(
                f"Condition on {condition.field!r} with 'eq' needs a value; a missing field never matches"
            )
        if condition.operator in ("gt", "lt") and _as_number(condition.value) is None:
            raise ValueError(
                f"Condition on {condition.field!r} with {condition.operator!r} needs a number, "
                f"got {condition.value!r}"
            )
        if condition.operator == "matches":
            if not isinstance(condition.value, str):
                raise ValueError("A 'matches' condition needs a regular expression string")
            if len(condition.value) > MAX_PATTERN_LENGTH:
                raise ValueError(
                    f"Regular expression is longer than {MAX_PATTERN_LENGTH} characters"
                )
            try:
                re.compile(condition.value)
            except re.error as exc:
                raise ValueError(f"Invalid regular expression: {exc}") from exc
            # Evaluation uses the bounded engine, so it must accept the pattern too.
            _compile_pattern(condition.value)
            if _has_nested_repeat(condition.value):
                raise ValueError(
                    "Regular expression repeats a group that itself repeats (like (a+)+), "
                    "which can take exponential time to match"
                )


def _has_nested_repeat(pattern: str) -> bool:
    """True if a repeated group contains another repeat, the usual shape of
    catastrophic backtracking such as ``(a+)+`` or ``(a|a*)*``."""
    try:
        from re import _parser as sre_parse  # type: ignore[attr-defined]
    except ImportError:  # Python < 3.11
        import sre_parse  # type: ignore[no-redef]

    repeat_ops = {sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT}
    possessive = getattr(sre_parse, "POSSESSIVE_REPEAT", None)
    if possessive is not None:
        repeat_ops.add(possessive)

    def walk(items: Any, inside_repeat: bool) -> bool:
        for op, arg in items:
            if op in repeat_ops:
                low, high, sub = arg
                if inside_repeat and low != high:
                    return True
                if walk(sub, inside_repeat or high > 1):
                    return True
            elif op == sre_parse.SUBPATTERN:
                if walk(arg[-1], inside_repeat):
                    return True
            elif op == sre_parse.BRANCH:
                if any(walk(branch, inside_repeat) for branch in arg[1]):
                    return True
            elif op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT):
                if walk(arg[1], inside_repeat):
                    return True
        return False

    try:
        return walk(sre_parse.parse(pattern), False)
    except Exception:  # noqa: BLE001 - re.compile already accepted it
        return False


class TriggerFire(BaseModel):
    """Record of a trigger firing."""

    trigger_id: str
    fired_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    memory_id: str
    event: TriggerEvent
    success: bool = True
    error: Optional[str] = None


class Trigger(BaseModel):
    """A registered trigger."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    user_id: str
    event: TriggerEvent
    conditions: list[TriggerCondition] = Field(default_factory=list)
    action: TriggerAction = TriggerAction.LOG
    action_config: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fired_count: int = 0


class TriggerManager:
    """Manages triggers and evaluates them on memory events."""

    def __init__(self, webhook_timeout: int = 10) -> None:
        self.webhook_timeout = webhook_timeout
        self._triggers: dict[str, Trigger] = {}  # trigger_id -> Trigger
        # Kept in memory only, so capped per trigger and per user: every
        # matching event adds one entry, and one trigger or user mustn't push
        # out another user's history.
        self._fire_history: dict[str, deque[TriggerFire]] = {}
        self._user_fire_count: dict[str, int] = {}
        # One lock for the registry and the history, so registering, removing
        # and firing at the same time never leaves history without a trigger.
        self._lock = threading.RLock()
        self._history_lock = self._lock  # kept for callers of the old name

    def register_trigger(self, trigger: Trigger) -> Trigger:
        """Register a new trigger.

        Args:
            trigger: Trigger to register.

        Returns:
            The registered Trigger.

        Raises:
            ValueError: if the webhook or a condition is invalid, or the user
                already has ``MAX_TRIGGERS_PER_USER`` triggers.
        """
        if trigger.action == TriggerAction.WEBHOOK:
            validate_webhook_url(str(trigger.action_config.get("url") or ""))
        validate_conditions(trigger.conditions)
        with self._lock:
            owned = sum(
                1
                for existing in self._triggers.values()
                if existing.user_id == trigger.user_id and existing.id != trigger.id
            )
            if owned >= MAX_TRIGGERS_PER_USER:
                raise ValueError(
                    f"A user can have at most {MAX_TRIGGERS_PER_USER} triggers; remove one first"
                )
            self._triggers[trigger.id] = trigger
        logger.info(
            f"Registered trigger '{trigger.name}' (id={trigger.id}) "
            f"for event={trigger.event.value}, user={trigger.user_id}"
        )
        return trigger

    def remove_trigger(self, trigger_id: str, user_id: str) -> bool:
        """Remove a trigger.

        Args:
            trigger_id: ID of the trigger to remove.
            user_id: Must match trigger owner.

        Returns:
            True if removed, False if not found or unauthorized.
        """
        with self._lock:
            trigger = self._triggers.get(trigger_id)
            if trigger is None:
                return False
            if trigger.user_id != user_id:
                logger.warning(
                    f"User {user_id} tried to remove trigger {trigger_id} owned by {trigger.user_id}"
                )
                return False
            del self._triggers[trigger_id]
            dropped = self._fire_history.pop(trigger_id, None)
            if dropped:
                self._forget_fires(trigger.user_id, len(dropped))
        logger.info(f"Removed trigger {trigger_id}")
        return True

    def _forget_fires(self, user_id: str, count: int) -> None:
        left = self._user_fire_count.get(user_id, 0) - count
        if left > 0:
            self._user_fire_count[user_id] = left
        else:
            self._user_fire_count.pop(user_id, None)

    def list_triggers(self, user_id: str) -> list[Trigger]:
        """List all triggers for a user.

        Args:
            user_id: Filter by user.

        Returns:
            List of Trigger objects.
        """
        with self._lock:
            return [t for t in self._triggers.values() if t.user_id == user_id]

    def get_trigger(self, trigger_id: str) -> Optional[Trigger]:
        """Get a trigger by ID."""
        with self._lock:
            return self._triggers.get(trigger_id)

    def get_fire_history(self, trigger_id: str, limit: int = 50) -> list[TriggerFire]:
        """Get fire history for a trigger."""
        with self._lock:
            history = list(self._fire_history.get(trigger_id, ()))
        history.sort(key=lambda f: f.fired_at, reverse=True)
        return history[:limit]

    def evaluate_triggers(
        self,
        event: TriggerEvent,
        memory_data: dict[str, Any],
        user_id: str,
    ) -> list[TriggerFire]:
        """Evaluate all triggers for a user on a given event.

        Args:
            event: The event type that occurred.
            memory_data: Dict of memory fields (id, text, type, importance, tags, etc.)
            user_id: The user whose triggers to evaluate.

        Returns:
            List of TriggerFire records for triggers that matched and fired.
        """
        fires: list[TriggerFire] = []
        # Take a snapshot, so a trigger registered or removed meanwhile can't
        # change the dict while it is read.
        with self._lock:
            user_triggers = [
                t
                for t in self._triggers.values()
                if t.user_id == user_id and t.enabled and t.event == event
            ]

        for trigger in user_triggers:
            # One trigger's bad condition must not stop the user's other triggers.
            try:
                matched = self._check_conditions(trigger.conditions, memory_data)
            except Exception as exc:
                logger.warning(f"Skipping trigger {trigger.id}: condition check failed: {exc}")
                continue
            if matched:
                with self._lock:
                    still_registered = self._triggers.get(trigger.id) is trigger
                if not still_registered:
                    continue  # removed while the others ran
                fire = self._fire_trigger(trigger, event, memory_data)
                fires.append(fire)

        return fires

    def _check_conditions(
        self, conditions: list[TriggerCondition], memory_data: dict[str, Any]
    ) -> bool:
        """Check if all conditions match the memory data."""
        if not conditions:
            return True  # No conditions = always match

        for condition in conditions:
            field_value = memory_data.get(condition.field)
            if not self._evaluate_condition(field_value, condition.operator, condition.value):
                return False

        return True

    @staticmethod
    def _evaluate_condition(field_value: Any, operator: str, expected: Any) -> bool:
        """Evaluate a single condition."""
        if field_value is None:
            return False

        if operator == "eq":
            return field_value == expected
        if operator in ("gt", "lt"):
            # A field that isn't a number (text, tags) simply doesn't match.
            left = _as_number(field_value)
            right = _as_number(expected)
            if left is None or right is None:
                return False
            return left > right if operator == "gt" else left < right
        if operator == "contains":
            if isinstance(field_value, list):
                return expected in field_value
            return str(expected) in str(field_value)
        if operator == "matches":
            return _bounded_search(str(expected), str(field_value))

        logger.warning(f"Unknown operator: {operator}")
        return False

    def _fire_trigger(
        self,
        trigger: Trigger,
        event: TriggerEvent,
        memory_data: dict[str, Any],
    ) -> TriggerFire:
        """Execute the trigger action."""
        memory_id = str(memory_data.get("id", "unknown"))
        success = True
        error: Optional[str] = None

        try:
            if trigger.action == TriggerAction.LOG:
                self._fire_log(trigger, event, memory_data)
            elif trigger.action == TriggerAction.WEBHOOK:
                self._fire_webhook(trigger, event, memory_data)
            elif trigger.action == TriggerAction.WEBSOCKET:
                self._fire_websocket(trigger, event, memory_data)
        except Exception as e:
            success = False
            error = str(e)
            logger.error(f"Trigger {trigger.id} fire failed: {e}")

        with self._lock:
            # Timestamp and append together, so the history stays in time order.
            fire = TriggerFire(
                trigger_id=trigger.id,
                memory_id=memory_id,
                event=event,
                success=success,
                error=error,
            )
            if self._triggers.get(trigger.id) is not trigger:
                # Removed while its action ran: keep no history for it.
                return fire
            trigger.fired_count += 1
            self._record_fire(trigger, fire)
        return fire

    def _record_fire(self, trigger: Trigger, fire: TriggerFire) -> None:
        """Append a fire, keeping both the per-trigger and per-user caps. Lock held."""
        history = self._fire_history.get(trigger.id)
        if history is None:
            history = deque()
            self._fire_history[trigger.id] = history
        history.append(fire)
        count = self._user_fire_count.get(trigger.user_id, 0) + 1
        if len(history) > MAX_FIRE_HISTORY:
            history.popleft()
            count -= 1
        while count > MAX_USER_FIRE_HISTORY:
            # Drop this user's oldest fire, from whichever of their triggers has it.
            oldest: Optional[deque[TriggerFire]] = None
            for trigger_id, fires in self._fire_history.items():
                owner = self._triggers.get(trigger_id)
                if not fires or owner is None or owner.user_id != trigger.user_id:
                    continue
                if oldest is None or fires[0].fired_at < oldest[0].fired_at:
                    oldest = fires
            if oldest is None:
                break
            oldest.popleft()
            count -= 1
        self._user_fire_count[trigger.user_id] = count

    @staticmethod
    def _fire_log(
        trigger: Trigger,
        event: TriggerEvent,
        memory_data: dict[str, Any],
    ) -> None:
        """Log trigger firing."""
        logger.info(
            f"TRIGGER FIRED: '{trigger.name}' on {event.value} "
            f"for memory {memory_data.get('id', 'unknown')}"
        )

    def _fire_webhook(
        self,
        trigger: Trigger,
        event: TriggerEvent,
        memory_data: dict[str, Any],
    ) -> None:
        """POST to a webhook URL."""
        url = trigger.action_config.get("url")
        if not url:
            raise ValueError("Webhook trigger missing 'url' in action_config")
        validate_webhook_url(str(url))

        try:
            import httpx

            payload = {
                "trigger_id": trigger.id,
                "trigger_name": trigger.name,
                "event": event.value,
                "memory": memory_data,
                "fired_at": datetime.now(timezone.utc).isoformat(),
            }
            transport = create_validating_webhook_transport()
            with httpx.Client(
                timeout=self.webhook_timeout,
                follow_redirects=False,
                trust_env=False,
                transport=transport,
            ) as http_client:
                response = http_client.post(str(url), json=payload)
                response.raise_for_status()
            logger.info(f"Webhook fired to {url}, status={response.status_code}")
        except ImportError:
            logger.warning("httpx not installed, webhook trigger skipped")
        except Exception as e:
            raise RuntimeError(f"Webhook POST to {url} failed: {e}") from e

    @staticmethod
    def _fire_websocket(
        trigger: Trigger,
        event: TriggerEvent,
        memory_data: dict[str, Any],
    ) -> None:
        """Emit a websocket event. Non-blocking best-effort."""
        try:
            import asyncio

            from hippocampai.api.websocket import sio

            payload = {
                "trigger_id": trigger.id,
                "trigger_name": trigger.name,
                "event": event.value,
                "memory": memory_data,
                "fired_at": datetime.now(timezone.utc).isoformat(),
            }

            loop: Optional[asyncio.AbstractEventLoop] = None
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass

            if loop and loop.is_running():
                loop.create_task(
                    sio.emit(
                        "trigger:fired",
                        payload,
                        room=f"user:{trigger.user_id}",
                    )
                )
            else:
                logger.debug("No running event loop, websocket trigger skipped")
        except Exception as e:
            logger.warning(f"Websocket trigger fire failed: {e}")
