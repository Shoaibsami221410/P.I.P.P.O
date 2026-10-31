"""
Execution Manager for ACI.
Handles asynchronous task execution, hardware safety timeouts, deterministic memoization caching,
and real-time event broadcasting to UI listeners.
"""

import time
import math
import hashlib
import json
import queue
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Dict, List, Optional, Set
import numpy as np
from app.core.logging import logger

_SHUTDOWN_SENTINEL = object()

def _normalize_for_cache(val: Any, visited: Optional[Set[int]] = None) -> Any:
    """
    Canonically normalizes Python, NumPy, and SymPy objects for deterministic hashing.
    Preserves distinctions between list, tuple, set, bool, and int.
    Raises TypeError for unserializable or unhashable objects.
    """
    if visited is None:
        visited = set()

    # Circular reference guard
    if isinstance(val, (dict, list, tuple, set, frozenset, np.ndarray)):
        obj_id = id(val)
        if obj_id in visited:
            raise TypeError("Circular reference detected in parameters.")
        visited.add(obj_id)

    try:
        if val is None:
            return {"_t": "none"}

        # Boolean must be checked before int because bool subclasses int
        if isinstance(val, (bool, np.bool_)):
            return {"_t": "bool", "v": bool(val)}

        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return {"_t": "int", "v": int(val)}

        if isinstance(val, (float, np.floating)):
            f_val = float(val)
            if math.isnan(f_val) or math.isinf(f_val):
                raise TypeError("Non-finite float cannot be reliably cached.")
            return {"_t": "float", "v": f_val.hex() if hasattr(f_val, "hex") else str(f_val)}

        if isinstance(val, str):
            return {"_t": "str", "v": val}

        if isinstance(val, (bytes, bytearray)):
            return {"_t": "bytes", "v": bytes(val).hex()}

        if isinstance(val, (complex, np.complexfloating)):
            c_val = complex(val)
            if math.isnan(c_val.real) or math.isnan(c_val.imag) or math.isinf(c_val.real) or math.isinf(c_val.imag):
                raise TypeError("Non-finite complex number cannot be reliably cached.")
            return {
                "_t": "complex",
                "real": c_val.real.hex() if hasattr(c_val.real, "hex") else str(c_val.real),
                "imag": c_val.imag.hex() if hasattr(c_val.imag, "hex") else str(c_val.imag)
            }

        if isinstance(val, list):
            return {"_t": "list", "v": [_normalize_for_cache(x, visited) for x in val]}

        if isinstance(val, tuple):
            return {"_t": "tuple", "v": [_normalize_for_cache(x, visited) for x in val]}

        if isinstance(val, (set, frozenset)):
            normalized_items = [_normalize_for_cache(x, visited) for x in val]
            sorted_items = sorted(normalized_items, key=lambda x: json.dumps(x, sort_keys=True))
            tag = "frozenset" if isinstance(val, frozenset) else "set"
            return {"_t": tag, "v": sorted_items}

        if isinstance(val, dict):
            items = []
            for k, v in val.items():
                items.append({
                    "k": _normalize_for_cache(k, visited),
                    "v": _normalize_for_cache(v, visited)
                })
            items.sort(key=lambda item: json.dumps(item["k"], sort_keys=True))
            return {"_t": "dict", "v": items}

        if isinstance(val, np.ndarray):
            return {
                "_t": "ndarray",
                "dtype": str(val.dtype),
                "shape": list(val.shape),
                "v": _normalize_for_cache(val.tolist(), visited)
            }

        # SymPy expression
        if type(val).__module__.startswith("sympy"):
            return {"_t": "sympy", "cls": type(val).__name__, "v": str(val)}

        raise TypeError(f"Type '{type(val).__name__}' cannot be canonically serialized for caching.")

    finally:
        if isinstance(val, (dict, list, tuple, set, frozenset, np.ndarray)):
            visited.discard(obj_id)


class ExecutionManager:
    """
    Executes heavy computational tasks asynchronously, protects against freezes with timeouts,
    caches deterministic results, and broadcasts execution events to registered UI listeners.
    """

    def __init__(
        self,
        max_workers: int = 4,
        default_timeout_sec: float = 12.0,
        max_cache_size: int = 256
    ):
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise ValueError(f"max_workers must be an integer >= 1, got '{max_workers}'.")
        self.max_workers = min(max_workers, 32)

        if isinstance(default_timeout_sec, bool) or not isinstance(default_timeout_sec, (int, float)):
            raise ValueError(f"default_timeout_sec must be a positive float, got '{default_timeout_sec}'.")
        t_val = float(default_timeout_sec)
        if math.isnan(t_val) or math.isinf(t_val) or t_val <= 0.0:
            raise ValueError(f"default_timeout_sec must be positive and finite, got {default_timeout_sec}.")
        self.default_timeout_sec = t_val

        self.max_cache_size = max(1, int(max_cache_size))
        self.cache: OrderedDict[str, Any] = OrderedDict()
        self.cache_lock = threading.Lock()

        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="ACI-Worker")
        self._pool_lock = threading.Lock()
        self._running_futures: Set[Any] = set()
        self._timed_out_futures: Set[Any] = set()
        self._is_shutdown = False

        self._listener_lock = threading.Lock()
        self.event_listeners: List[Callable[[Dict[str, Any]], None]] = []

        # Event queue & background dispatcher thread
        self._event_queue: queue.Queue = queue.Queue(maxsize=1024)
        self._event_lock = threading.Lock()
        self._accepting_events = True
        self._dispatcher_running = True
        self._dispatcher_terminated = False
        self._dispatcher_thread = threading.Thread(
            target=self._event_dispatcher_loop,
            name="ACI-EventDispatcher",
            daemon=True
        )
        self._dispatcher_thread.start()

    def register_event_listener(self, listener: Callable[[Dict[str, Any]], None]):
        """
        Registers a callback that receives computation telemetry events.
        Thread-safe under self._listener_lock.
        """
        with self._listener_lock:
            if listener not in self.event_listeners:
                self.event_listeners.append(listener)

    def unregister_event_listener(self, listener: Callable[[Dict[str, Any]], None]):
        """
        Unregisters a telemetry callback. Thread-safe under self._listener_lock.
        """
        with self._listener_lock:
            if listener in self.event_listeners:
                self.event_listeners.remove(listener)

    def emit_event(self, event_type: str, details: Optional[Dict[str, Any]] = None):
        """
        Dispatches a computation lifecycle event asynchronously via the bounded event queue.
        Stops accepting events after shutdown begins. Never blocks the caller.
        Uses dedicated self._event_lock (separate from self._pool_lock).
        """
        payload = {
            "type": "computation",
            "event": event_type,
            "timestamp": time.time(),
            "details": details or {}
        }

        with self._event_lock:
            if not self._accepting_events or not self._dispatcher_running:
                return

            try:
                self._event_queue.put_nowait(payload)
            except queue.Full:
                # Drop oldest event to protect memory and prevent blocking
                try:
                    self._event_queue.get_nowait()
                    self._event_queue.task_done()
                except queue.Empty:
                    pass
                try:
                    self._event_queue.put_nowait(payload)
                except queue.Full:
                    pass

    def _event_dispatcher_loop(self):
        """
        Background loop consuming events from the queue and invoking registered listeners.
        Guarantees listener isolation: exceptions in one listener cannot halt others or the thread.
        """
        try:
            while True:
                item = self._event_queue.get()
                if item is _SHUTDOWN_SENTINEL:
                    self._event_queue.task_done()
                    break

                with self._listener_lock:
                    listeners = list(self.event_listeners)

                for listener in listeners:
                    try:
                        listener(item)
                    except Exception as e:
                        logger.warning(f"[ExecutionManager] Failed to dispatch event to listener: {e}")

                self._event_queue.task_done()
        finally:
            self._dispatcher_running = False
            self._dispatcher_terminated = True

    def _generate_cache_key(self, engine_name: str, params: Dict[str, Any]) -> Optional[str]:
        """
        Generates a deterministic SHA-256 cache key from engine name and canonicalized parameters.
        Returns None if parameters contain unhashable or non-deterministic objects (bypassing cache).
        """
        try:
            normalized = _normalize_for_cache(params)
            serialized = json.dumps(normalized, sort_keys=True)
            raw = f"{engine_name}:{serialized}"
            return hashlib.sha256(raw.encode('utf-8')).hexdigest()
        except (TypeError, ValueError, OverflowError, RecursionError):
            return None

    def clear_cache(self):
        """Clears all cached computational results."""
        with self.cache_lock:
            self.cache.clear()

    def run_computation(
        self,
        engine_name: str,
        func: Callable[..., Any],
        *args,
        use_cache: bool = False,
        timeout_sec: Optional[float] = None,
        cache_params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Any:
        """
        Executes a computation function with safety timeouts, capacity management, and LRU memoization.
        """
        if timeout_sec is not None:
            if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
                raise ValueError(f"timeout_sec must be a positive float, got '{timeout_sec}'.")
            t_val = float(timeout_sec)
            if math.isnan(t_val) or math.isinf(t_val) or t_val <= 0.0:
                raise ValueError(f"timeout_sec must be a positive finite number, got '{timeout_sec}'.")
            timeout = t_val
        else:
            timeout = self.default_timeout_sec

        # 1. Check cache if requested
        cache_key = None
        if use_cache:
            params_to_hash = cache_params if cache_params is not None else {"args": list(args), "kwargs": kwargs}
            cache_key = self._generate_cache_key(engine_name, params_to_hash)
            if cache_key is not None:
                with self.cache_lock:
                    if cache_key in self.cache:
                        self.cache.move_to_end(cache_key)
                        logger.info(f"[ExecutionManager] Cache hit for {engine_name}")
                        self.emit_event("CACHE_HIT", {"engine": engine_name})
                        return self.cache[cache_key]

        # 2. Worker capacity check under pool lock
        with self._pool_lock:
            if self._is_shutdown:
                raise RuntimeError("ExecutionManager has been shut down; no new computations can be scheduled.")

            # Purge completed futures
            self._running_futures = {f for f in self._running_futures if not f.done()}
            self._timed_out_futures = {f for f in self._timed_out_futures if not f.done()}

            # Capacity check: If all workers are occupied by unfinished timed-out tasks, fast-fail
            if len(self._timed_out_futures) >= self.max_workers:
                self.emit_event("TASK_REJECTED", {
                    "engine": engine_name,
                    "reason": "worker_pool_exhausted"
                })
                raise RuntimeError(
                    f"ExecutionManager worker pool exhausted ({len(self._timed_out_futures)}/{self.max_workers} "
                    f"workers occupied by unfinished timed-out tasks). Cannot schedule new computations."
                )

            self.emit_event("TASK_DISPATCHED", {"engine": engine_name, "timeout": timeout})
            start_time = time.time()
            future = self.executor.submit(func, *args, **kwargs)
            self._running_futures.add(future)

        def _on_future_done(f):
            with self._pool_lock:
                self._running_futures.discard(f)
                self._timed_out_futures.discard(f)

        future.add_done_callback(_on_future_done)

        # 3. Wait for execution with timeout
        try:
            result = future.result(timeout=timeout)
            duration_ms = (time.time() - start_time) * 1000

            if use_cache and cache_key is not None:
                with self.cache_lock:
                    if len(self.cache) >= self.max_cache_size:
                        self.cache.popitem(last=False) # LRU eviction
                    self.cache[cache_key] = result
                    self.cache.move_to_end(cache_key)

            self.emit_event("TASK_COMPLETED", {"engine": engine_name, "duration_ms": duration_ms})
            return result

        except FuturesTimeoutError:
            with self._pool_lock:
                self._running_futures.discard(future)
                if not future.done():
                    self._timed_out_futures.add(future)

            duration_ms = (time.time() - start_time) * 1000
            self.emit_event("TASK_TIMEOUT", {"engine": engine_name, "duration_ms": duration_ms})
            logger.error(f"[ExecutionManager] Execution timed out after {timeout}s for {engine_name}")
            raise TimeoutError(f"Computation exceeded maximum execution budget of {timeout:.1f}s.")

        except Exception as e:
            with self._pool_lock:
                self._running_futures.discard(future)
            duration_ms = (time.time() - start_time) * 1000
            self.emit_event("TASK_FAILED", {"engine": engine_name, "error": str(e), "duration_ms": duration_ms})
            logger.error(f"[ExecutionManager] Computation failed in {engine_name}: {e}")
            raise e

    def shutdown(self, wait: bool = True, cancel_futures: bool = True, timeout: float = 2.0) -> bool:
        """
        Idempotent shutdown for ExecutionManager.
        Flushes and stops event dispatcher, shuts down thread pool executor, and returns
        True only if the dispatcher thread has verified termination.
        Subsequent calls with wait=True wait for executor and dispatcher completion.
        """
        with self._pool_lock:
            already_shutdown = self._is_shutdown
            self._is_shutdown = True

        with self._event_lock:
            if self._accepting_events:
                self._accepting_events = False
                # Enqueue shutdown sentinel to event queue; drop item if full to prevent blocking
                while True:
                    try:
                        self._event_queue.put_nowait(_SHUTDOWN_SENTINEL)
                        break
                    except queue.Full:
                        try:
                            self._event_queue.get_nowait()
                            self._event_queue.task_done()
                        except queue.Empty:
                            pass

        if not already_shutdown:
            self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)
        elif wait:
            self.executor.shutdown(wait=True, cancel_futures=cancel_futures)

        if wait and self._dispatcher_thread.is_alive():
            self._dispatcher_thread.join(timeout=timeout)

        return self._dispatcher_terminated


execution_manager = ExecutionManager()
