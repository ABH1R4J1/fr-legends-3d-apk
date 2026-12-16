"""Lightweight UDP LAN / Hotspot Multiplayer session for FR Legends 3D."""

from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


DEFAULT_PORT = 50505


def get_local_ip() -> str:
    """Best-effort local LAN / Hotspot IPv4 address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@dataclass
class RemotePlayerState:
    peer_id: str
    name: str
    track_id: str
    car_model: str
    use_stock_paint: bool
    body_color: Tuple[float, float, float]
    pos: List[float]
    vel: List[float]
    yaw: float
    steer_angle: float
    wheel_spin: float
    is_drifting: bool
    braking: bool
    boosting: bool
    last_seen: float = field(default_factory=time.monotonic)


class MultiplayerSession:
    """UDP Host/Client session supporting multi-player room sync on LAN/Hotspot/VPN."""

    def __init__(self) -> None:
        self.role: str = "NONE"       # "NONE", "HOST", "CLIENT"
        self.sock: socket.socket | None = None
        self.host_ip: str = "127.0.0.1"
        self.port: int = DEFAULT_PORT
        self.local_id: str = f"P{uuid.uuid4().hex[:8]}"
        self.status_msg: str = ""
        self.connected: bool = False

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._peers: Dict[str, Tuple[Tuple[str, int], RemotePlayerState]] = {}
        self._last_send = 0.0
        self.host_track_id: str | None = None

    def start_host(self, port: int = DEFAULT_PORT) -> bool:
        self.stop()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", port))
            sock.settimeout(0.2)
        except OSError as exc:
            self.status_msg = f"Host error: {exc}"
            return False

        self.sock = sock
        self.role = "HOST"
        self.port = port
        self.host_ip = get_local_ip()
        self.connected = True
        self.status_msg = f"HOSTING ON {self.host_ip}:{port}"
        self._start_recv_thread()
        return True

    def start_client(self, host_ip: str, port: int = DEFAULT_PORT) -> bool:
        self.stop()
        host_ip = host_ip.strip() or "127.0.0.1"
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("0.0.0.0", 0))
            sock.settimeout(0.2)
        except OSError as exc:
            self.status_msg = f"Client error: {exc}"
            return False

        self.sock = sock
        self.role = "CLIENT"
        self.host_ip = host_ip
        self.port = port
        self.connected = True
        self.status_msg = f"JOINING {host_ip}:{port}..."
        self._start_recv_thread()
        return True

    def stop(self) -> None:
        self._running = False
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        with self._lock:
            self._peers.clear()
        self.role = "NONE"
        self.connected = False
        self.host_track_id = None

    def _start_recv_thread(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()

    def _recv_loop(self) -> None:
        while self._running and self.sock is not None:
            try:
                raw, addr = self.sock.recvfrom(8192)
            except socket.timeout:
                self._prune_stale()
                continue
            except OSError:
                break

            try:
                msg = json.loads(raw.decode("utf-8"))
            except Exception:
                continue

            now = time.monotonic()
            mtype = msg.get("t")
            if self.role == "HOST" and mtype == "state":
                pid = msg.get("id")
                if not pid or pid == self.local_id:
                    continue
                st = self._parse_state(msg, now)
                with self._lock:
                    self._peers[pid] = (addr, st)
            elif self.role == "CLIENT" and mtype == "world":
                self.host_track_id = msg.get("trk")
                players = msg.get("p", [])
                with self._lock:
                    seen = set()
                    for item in players:
                        pid = item.get("id")
                        if not pid or pid == self.local_id:
                            continue
                        st = self._parse_state(item, now)
                        self._peers[pid] = (addr, st)
                        seen.add(pid)
                    # Remove peers dropped by host
                    for k in list(self._peers.keys()):
                        if k not in seen:
                            del self._peers[k]
                self.status_msg = f"CONNECTED TO {self.host_ip} ({len(self._peers) + 1} PLAYERS)"

            self._prune_stale()

    def _parse_state(self, d: dict, now: float) -> RemotePlayerState:
        bc = d.get("bc", [0.9, 0.2, 0.2])
        return RemotePlayerState(
            peer_id=str(d.get("id", "?")),
            name=str(d.get("n", "DRIVER"))[:16],
            track_id=str(d.get("trk", "drift_park")),
            car_model=str(d.get("m", "P911:930")),
            use_stock_paint=bool(d.get("sp", True)),
            body_color=(float(bc[0]), float(bc[1]), float(bc[2])),
            pos=[float(x) for x in d.get("p", [0.0, 0.0, 0.0])],
            vel=[float(x) for x in d.get("v", [0.0, 0.0, 0.0])],
            yaw=float(d.get("y", 0.0)),
            steer_angle=float(d.get("sa", 0.0)),
            wheel_spin=float(d.get("ws", 0.0)),
            is_drifting=bool(d.get("dr", False)),
            braking=bool(d.get("br", False)),
            boosting=bool(d.get("bo", False)),
            last_seen=now,
        )

    def _prune_stale(self) -> None:
        now = time.monotonic()
        with self._lock:
            for k in list(self._peers.keys()):
                if now - self._peers[k][1].last_seen > 4.0:
                    del self._peers[k]

    def send_local_state(self, car, name: str, track_id: str) -> None:
        if self.role == "NONE" or self.sock is None:
            return
        now = time.monotonic()
        if now - self._last_send < (1.0 / 30.0):
            return
        self._last_send = now

        local_pkt = {
            "id": self.local_id,
            "n": name,
            "trk": track_id,
            "m": car.car_model,
            "sp": car.use_stock_paint,
            "bc": [round(float(c), 2) for c in car.body_color],
            "p": [round(float(car.pos[0]), 3), round(float(car.pos[1]), 3), round(float(car.pos[2]), 3)],
            "v": [round(float(car.vel[0]), 2), round(float(car.vel[1]), 2), round(float(car.vel[2]), 2)],
            "y": round(float(car.yaw), 4),
            "sa": round(float(car.steer_angle), 3),
            "ws": round(float(car.wheel_spin), 2),
            "dr": bool(car.is_drifting),
            "br": bool(car.braking),
            "bo": bool(car.boosting),
        }

        if self.role == "CLIENT":
            payload = json.dumps({"t": "state", **local_pkt}).encode("utf-8")
            try:
                self.sock.sendto(payload, (self.host_ip, self.port))
            except OSError:
                pass
        elif self.role == "HOST":
            with self._lock:
                peer_items = list(self._peers.items())
            all_players = [local_pkt]
            for pid, (_, st) in peer_items:
                all_players.append({
                    "id": pid,
                    "n": st.name,
                    "trk": st.track_id,
                    "m": st.car_model,
                    "sp": st.use_stock_paint,
                    "bc": [round(c, 2) for c in st.body_color],
                    "p": [round(x, 3) for x in st.pos],
                    "v": [round(x, 2) for x in st.vel],
                    "y": round(st.yaw, 4),
                    "sa": round(st.steer_angle, 3),
                    "ws": round(st.wheel_spin, 2),
                    "dr": st.is_drifting,
                    "br": st.braking,
                    "bo": st.boosting,
                })
            world_pkt = json.dumps({"t": "world", "trk": track_id, "p": all_players}).encode("utf-8")
            for _, (addr, _) in peer_items:
                try:
                    self.sock.sendto(world_pkt, addr)
                except OSError:
                    pass

    def get_remote_states(self) -> Dict[str, RemotePlayerState]:
        with self._lock:
            return {pid: st for pid, (_, st) in self._peers.items()}

    def peer_count(self) -> int:
        with self._lock:
            return len(self._peers)
