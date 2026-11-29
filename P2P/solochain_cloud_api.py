import configparser
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot

try:
    from substrateinterface import Keypair, SubstrateInterface

    print("[P2P ENGINE]: Substrate python libraries found. Blockchain telemetry enabled.")
    HAS_SUBSTRATE = True
except ImportError:
    print("[P2P ENGINE]: Substrate python libraries not found. Blockchain telemetry disabled.")
    HAS_SUBSTRATE = False

FALLBACK_LOG_PATH = Path(__file__).resolve().parent / "fallback_telemetry.jsonl"


class TamperEvidentLocalLog:
    """Append-only SHA-256 hash-chained local fallback ledger (Issue #96)."""

    def __init__(self, log_path: Path = FALLBACK_LOG_PATH):
        self.log_path = log_path
        self._lock = threading.Lock()

    @staticmethod
    def _compute_hash(prev_hash: str, timestamp: str, device_id: str, payload: str) -> str:
        canonical = f"{prev_hash}|{timestamp}|{device_id}|{payload}".encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _get_last_hash(self) -> str:
        if not self.log_path.exists():
            return "GENESIS"
        last_line = ""
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return "GENESIS"
        try:
            return json.loads(last_line).get("record_hash", "GENESIS")
        except Exception:
            return "GENESIS"

    def append_event(self, device_id: str, payload: str, anchored_on_chain: bool = False) -> dict:
        with self._lock:
            prev_hash = self._get_last_hash()
            timestamp = datetime.now(timezone.utc).isoformat()
            record_hash = self._compute_hash(prev_hash, timestamp, device_id, payload)
            entry = {
                "timestamp": timestamp,
                "device_id": device_id,
                "payload": payload,
                "prev_hash": prev_hash,
                "record_hash": record_hash,
                "anchored_on_chain": anchored_on_chain,
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return entry

    def get_unanchored_entries(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        unanchored = []
        with self._lock:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                        if not entry.get("anchored_on_chain", False):
                            unanchored.append(entry)
                    except Exception:
                        continue
        return unanchored

    def mark_all_anchored(self):
        if not self.log_path.exists():
            return
        with self._lock:
            lines = []
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    entry["anchored_on_chain"] = True
                    lines.append(json.dumps(entry))
            with open(self.log_path, "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


class SubstrateTelemetryWorker(QThread):
    # Emits: (connection_state, is_secure, status_message, latest_block_hash)
    # connection_state in {"CONNECTING", "CONNECTED", "OFFLINE_FALLBACK", "MISSING_DEPS"}
    status_updated = Signal(str, bool, str, str)
    node_reconnected = Signal()

    def __init__(self, rpc_url="ws://127.0.0.1:9944"):
        super().__init__()
        self.rpc_url = rpc_url
        self._running = True
        self.test_device_id = "drone_01"
        self.encoded_device_key = list(self.test_device_id.encode("utf-8"))

    def update_endpoint(self, new_url):
        print(f"[P2P ENGINE]: Re-targeting blockchain ledger server node interface to: {new_url}")
        self.rpc_url = new_url

    @staticmethod
    def _format_commitment(raw_val) -> str | None:
        if not raw_val:
            return None
        if isinstance(raw_val, str):
            return raw_val
        if isinstance(raw_val, (bytes, bytearray)):
            return "0x" + bytes(raw_val).hex()
        if isinstance(raw_val, list):
            return "0x" + bytes(raw_val).hex()
        return str(raw_val)

    def run(self):
        last_processed_commitment = None
        was_offline = True

        while self._running:
            if not HAS_SUBSTRATE:
                self.status_updated.emit(
                    "MISSING_DEPS",
                    False,
                    "Substrate Python dependencies missing. Offline fallback log active.",
                    "MISSING DEPENDENCIES",
                )
                time.sleep(2.0)
                continue

            self.status_updated.emit(
                "CONNECTING",
                False,
                f"Connecting to Substrate ledger at {self.rpc_url}...",
                "Negotiating Handshake...",
            )

            try:
                substrate = SubstrateInterface(url=self.rpc_url)
                substrate.init_runtime()

                if was_offline:
                    was_offline = False
                    self.node_reconnected.emit()

                self.status_updated.emit(
                    "CONNECTED",
                    True,
                    "Handshake verified with active validator block node.\nStandby state idle.",
                    "Awaiting Block Updates...",
                )

                while self._running:
                    block_hash = substrate.get_block_hash()
                    result = substrate.query(
                        module="Template",
                        storage_function="DeviceCommands",
                        params=[self.encoded_device_key],
                        block_hash=block_hash,
                    )

                    if result and result.value:
                        commitment = self._format_commitment(result.value)
                        if commitment and commitment != last_processed_commitment:
                            last_processed_commitment = commitment
                            status_msg = (
                                f"[OTA FLIGHT AUDIT]: Ledger Commitment Finalized!\n"
                                f"  Identity: {self.test_device_id}\n"
                                f"  Commitment: {commitment[:22]}..."
                            )
                            self.status_updated.emit("CONNECTED", True, status_msg, str(block_hash))

                    time.sleep(0.25)

            except Exception:
                was_offline = True
                self.status_updated.emit(
                    "OFFLINE_FALLBACK",
                    False,
                    "Node unreachable (Offline Fallback Active). Telemetry persisted to local SHA-256 hash chain.",
                    "OFFLINE FALLBACK",
                )
                time.sleep(2.5)

    def stop(self):
        self._running = False
        self.wait()


class SolochainCloudAPI(QObject):
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls, *args, **kwargs)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        super().__init__()
        self.config = configparser.ConfigParser()
        self.config.optionxform = str
        self.root_object = None
        self.substrate = None
        self.blockchain_keypair = None
        self.rpc_url = "ws://127.0.0.1:9944"
        self.local_log = TamperEvidentLocalLog()
        self._tx_lock = threading.Lock()

        self.telemetry_worker = SubstrateTelemetryWorker(self.rpc_url)
        self.telemetry_worker.status_updated.connect(self.handle_blockchain_status)
        self.telemetry_worker.node_reconnected.connect(self._flush_offline_fallback_queue)
        self.telemetry_worker.start()
        self._initialized = True

        if HAS_SUBSTRATE:
            self.init_blockchain_connection()

    def calculate_file_sha256(self, file_path):
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return "0x" + sha256_hash.hexdigest()
        except Exception as e:
            print(f"[HASH ERROR]: Could not compute SHA-256 for {file_path}: {e}")
            return None

    def init_blockchain_connection(self):
        print("[BLOCKCHAIN LOG]: Connecting to local Substrate node...")
        try:
            self.substrate = SubstrateInterface(url=self.rpc_url)
            self.substrate.init_runtime()
            self.blockchain_keypair = Keypair.create_from_uri("//Alice")
            print(f"[BLOCKCHAIN LOG]: Connected successfully! Chain: {self.substrate.chain}")
            self._flush_offline_fallback_queue()
        except Exception:
            self.substrate = None
            print("[BLOCKCHAIN MOCK LOG]: Substrate node offline. Local tamper-evident fallback active.")

    def set_root_object(self, root_object):
        self.root_object = root_object
        self.connect_signals()

    def connect_signals(self):
        if self.root_object is None:
            return
        try:
            tab_root = self.root_object.findChild(QObject, "cloudTabRoot")
            if tab_root:
                tab_root.updateSubstrateEndpoint.connect(self.handle_endpoint_switch)
        except Exception as e:
            print(f"Error connecting solochain signal: {e}")

    @Slot(str, bool, str, str)
    def handle_blockchain_status(self, conn_state, is_secure, message, block_hash):
        if not self.root_object:
            return
        cloud_tab = self.root_object.findChild(QObject, "cloudTabRoot")
        target_view = cloud_tab if cloud_tab else self.root_object
        if target_view:
            target_view.setProperty("connectionState", conn_state)
            target_view.setProperty("isP2pSecure", is_secure)
            target_view.setProperty("p2pStatusMessage", message)
            target_view.setProperty("latestBlockHash", block_hash)

    @Slot(str)
    def handle_endpoint_switch(self, new_url):
        self.rpc_url = new_url
        if self.telemetry_worker:
            self.telemetry_worker.update_endpoint(new_url)
        if HAS_SUBSTRATE:
            try:
                self.substrate = SubstrateInterface(url=new_url)
                self.substrate.init_runtime()
                self.blockchain_keypair = Keypair.create_from_uri("//Alice")
                self._flush_offline_fallback_queue()
            except Exception:
                self.substrate = None

    @Slot()
    def _flush_offline_fallback_queue(self):
        """Re-anchors any locally queued fallback events once the Substrate node reconnects."""
        if not HAS_SUBSTRATE:
            return
        if self.substrate is None:
            try:
                self.substrate = SubstrateInterface(url=self.rpc_url)
                self.substrate.init_runtime()
                self.blockchain_keypair = Keypair.create_from_uri("//Alice")
            except Exception:
                return
        pending = self.local_log.get_unanchored_entries()
        if not pending:
            return
        print(f"[FALLBACK SYNC]: Anchoring {len(pending)} queued offline events to Substrate...")
        all_synced = True
        for entry in pending:
            ok = self._submit_command_extrinsic(
                device_id=entry["device_id"],
                command=f"{entry['payload']}|HASH:{entry['record_hash']}",
            )
            if not ok:
                all_synced = False
                break
        if all_synced:
            self.local_log.mark_all_anchored()
            print("[FALLBACK SYNC]: All offline fallback entries anchored on-chain.")

    def _get_safe_nonce(self):
        try:
            result = self.substrate.rpc_request(
                "system_accountNextIndex",
                [self.blockchain_keypair.ss58_address],
            )
            return result.get("result", 0)
        except Exception:
            return 0

    def is_device_authorized(self, device_id):
        """Checks if device_id is whitelisted and ACTIVE on-chain (or offline fallback pass)."""
        clean_device_str = str(device_id).strip() or "drone_01"
        if not HAS_SUBSTRATE or not self.substrate:
            return "OFFLINE_PASS"
        try:
            result = self.substrate.query(
                module="Template",
                storage_function="AuthorizedDevices",
                params=[clean_device_str],
            )
            if result and hasattr(result, "value") and result.value is not None:
                if isinstance(result.value, (bytes, bytearray, list)):
                    status = bytes(result.value).decode("utf-8", errors="ignore")
                else:
                    status = str(result.value)
                return status == "ACTIVE"
            return False
        except Exception:
            self.substrate = None
            return "OFFLINE_PASS"

    def _submit_command_extrinsic(self, device_id: str, command: str) -> bool:
        if not HAS_SUBSTRATE or not self.substrate or not self.blockchain_keypair:
            return False
        with self._tx_lock:
            try:
                nonce = self._get_safe_nonce()
                call = self.substrate.compose_call(
                    call_module="Template",
                    call_function="transmit_command",
                    call_params={
                        "device_id": str(device_id).encode("utf-8"),
                        "command": str(command).encode("utf-8"),
                    },
                )
                extrinsic = self.substrate.create_signed_extrinsic(
                    call=call, keypair=self.blockchain_keypair, nonce=nonce
                )
                self.substrate.submit_extrinsic(extrinsic, wait_for_inclusion=False)
                return True
            except Exception as e:
                print(f"[BLOCKCHAIN ERROR]: Extrinsic submission failed, switching to offline fallback: {e}")
                self.substrate = None
                return False

    def send_telemetry_transaction(self, device_id, command):
        auth = self.is_device_authorized(device_id)
        if auth is False:
            print(f"[SECURITY BLOCKED]: Command transmission aborted for unauthorized device: {device_id}.")
            return False
        # Try anchoring on-chain if connected; otherwise persist to tamper-evident local fallback
        anchored = self._submit_command_extrinsic(device_id=device_id, command=command)
        entry = self.local_log.append_event(
            device_id=str(device_id),
            payload=str(command),
            anchored_on_chain=anchored,
        )
        if not anchored:
            print(
                f"[OFFLINE FALLBACK]: Event logged to tamper-evident local chain "
                f"(Hash: {entry['record_hash'][:16]}...)"
            )
        return True

    def send_brainwave_registration(self, device_id, file_path):
        auth = self.is_device_authorized(device_id)
        if auth is False:
            return False
        file_hash = self.calculate_file_sha256(file_path)
        if not file_hash:
            return False
        if not HAS_SUBSTRATE or not self.substrate:
            self.local_log.append_event(
                str(device_id), f"BRAINWAVE_HASH:{file_hash}", anchored_on_chain=False
            )
            return True
        with self._tx_lock:
            try:
                nonce = self._get_safe_nonce()
                call = self.substrate.compose_call(
                    call_module="Template",
                    call_function="register_brainwave",
                    call_params={
                        "device_id": str(device_id).encode("utf-8"),
                        "file_hash": str(file_hash).encode("utf-8"),
                    },
                )
                extrinsic = self.substrate.create_signed_extrinsic(
                    call=call, keypair=self.blockchain_keypair, nonce=nonce
                )
                self.substrate.submit_extrinsic(extrinsic, wait_for_inclusion=False)
                self.local_log.append_event(
                    str(device_id), f"BRAINWAVE_HASH:{file_hash}", anchored_on_chain=True
                )
                return True
            except Exception as e:
                print(f"[BLOCKCHAIN ERROR]: Registration failed, saved to fallback: {e}")
                self.substrate = None
                self.local_log.append_event(
                    str(device_id), f"BRAINWAVE_HASH:{file_hash}", anchored_on_chain=False
                )
                return True

    def check_latest_brain_prediction(self, device_id, file_path, prediction_command):
        file_hash = self.calculate_file_sha256(file_path) or f"0x_mock_{int(time.time())}"
        if not HAS_SUBSTRATE or not self.substrate:
            self.local_log.append_event(
                str(device_id), f"PREDICTION:{prediction_command}", anchored_on_chain=False
            )
            return True
        with self._tx_lock:
            try:
                nonce = self._get_safe_nonce()
                call = self.substrate.compose_call(
                    call_module="Template",
                    call_function="submit_prediction",
                    call_params={
                        "device_id": str(device_id).encode("utf-8"),
                        "file_hash": str(file_hash).encode("utf-8"),
                        "prediction": str(prediction_command).encode("utf-8"),
                    },
                )
                extrinsic = self.substrate.create_signed_extrinsic(
                    call=call, keypair=self.blockchain_keypair, nonce=nonce
                )
                self.substrate.submit_extrinsic(extrinsic, wait_for_inclusion=False)
                self.local_log.append_event(
                    str(device_id), f"PREDICTION:{prediction_command}", anchored_on_chain=True
                )
                return True
            except Exception as e:
                print(f"[BLOCKCHAIN ERROR]: Prediction broadcast failed, saved to fallback: {e}")
                self.substrate = None
                self.local_log.append_event(
                    str(device_id), f"PREDICTION:{prediction_command}", anchored_on_chain=False
                )
                return True

    def shutdown(self):
        if self.telemetry_worker:
            self.telemetry_worker.stop()