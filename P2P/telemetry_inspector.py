import argparse
import hashlib
import time
from pathlib import Path
from substrateinterface import SubstrateInterface


def init_node_connection(url="ws://127.0.0.1:9944"):
    print(f"[AUDITOR LOG]: Establishing handshake with ledger at {url}...")
    try:
        substrate = SubstrateInterface(url=url)
        print("[AUDITOR LOG]: Connection active. Monitoring finalized blocks...")
        return substrate
    except Exception as e:
        print(f"[AUDITOR LOG]: Cannot reach node. Re-trying in 5s... Details: {e}")
        return None


def parse_blockchain_vector(raw_val):
    """Converts raw vector bytes, int lists, or hex strings into UTF-8 text or hex."""
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        if raw_val.startswith("0x"):
            raw_bytes = bytes.fromhex(raw_val[2:])
            try:
                return raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return raw_val
        return raw_val
    if isinstance(raw_val, (bytes, bytearray)):
        try:
            return raw_val.decode("utf-8")
        except UnicodeDecodeError:
            return "0x" + bytes(raw_val).hex()
    if isinstance(raw_val, list):
        raw_bytes = bytes(raw_val)
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return "0x" + raw_bytes.hex()
    return str(raw_val)


def verify_file_against_chain(substrate: SubstrateInterface, device_id: str, file_path: str):
    """Computes SHA-256 of a local file/log and compares it against the on-chain commitment."""
    path = Path(file_path)
    if not path.exists():
        print(f"[VERIFY ERROR]: File not found -> {file_path}")
        return

    local_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded_key = list(device_id.encode("utf-8"))

    # Check both BrainwaveRegistry and DeviceCommands commitments on-chain
    for storage_fn in ("BrainwaveRegistry", "DeviceCommands"):
        result = substrate.query(
            module="Template",
            storage_function=storage_fn,
            params=[encoded_key],
        )
        on_chain_val = parse_blockchain_vector(result.value) if result else None
        if on_chain_val and local_hash in on_chain_val.replace("0x", ""):
            print(f"[VERIFY PASS]: Local file matches on-chain {storage_fn} commitment ({local_hash[:16]}...)")
            return

    print(f"[VERIFY MISMATCH]: Local SHA-256 ({local_hash[:16]}...) does NOT match on-chain commitment!")


def display_block_events(substrate: SubstrateInterface, block_num: int):
    """Fetches and prints finalized Template pallet events for a given block number."""
    block_hash = substrate.get_block_hash(block_num)
    if not block_hash:
        return

    for event in substrate.get_events(block_hash=block_hash):
        ev = event.value
        if ev.get("module_id") != "Template":
            continue

        event_id = ev.get("event_id")
        attrs = ev.get("attributes", {})
        device_id = parse_blockchain_vector(attrs.get("device_id"))

        if event_id == "CommandIssued":
            payload = parse_blockchain_vector(attrs.get("command_hash") or attrs.get("command"))
            tag = "[OTA ROBOTIC AUDIT]" if str(payload).startswith("MANUAL_NAO_") else "[OTA FLIGHT AUDIT]"
            print(f"\n{tag}: Block #{block_num} Finalized ({block_hash[:12]}...)")
            print(f"   • Identity   : {device_id}")
            print(f"   • Commitment : {payload}")

        elif event_id == "BrainwaveRegistered":
            file_hash = parse_blockchain_vector(attrs.get("file_hash"))
            print(f"\n[SECURE BLOCK DATA CRYPTO ANCHOR]: Block #{block_num} Finalized")
            print(f"   • Identity   : {device_id}")
            print(f"   • SHA-256    : {file_hash}")

        elif event_id == "BrainwavePredicted":
            prediction = parse_blockchain_vector(attrs.get("prediction"))
            print(f"\n[DECENTRALIZED MODEL PREDICTION]: Block #{block_num} Finalized")
            print(f"   • Identity   : {device_id}")
            print(f"   • Prediction : '{prediction}'")


def main():
    parser = argparse.ArgumentParser(description="Lightweight Substrate Telemetry Block Inspector")
    parser.add_argument("--url", default="ws://127.0.0.1:9944", help="Substrate RPC WebSocket URL")
    parser.add_argument("--verify", help="Path to local telemetry/EEG file to verify against on-chain hash")
    parser.add_argument("--device", default="drone_01", help="Device ID for verification (default: drone_01)")
    args = parser.parse_args()

    substrate = None
    last_finalized_block = 0

    while True:
        if not substrate:
            substrate = init_node_connection(url=args.url)
            if not substrate:
                time.sleep(5.0)
                continue

            if args.verify:
                verify_file_against_chain(substrate, args.device, args.verify)
                return

        try:
            finalized_hash = substrate.get_chain_finalised_head()
            latest_block = substrate.get_block_header(block_hash=finalized_hash)["header"]["number"]

            if latest_block > last_finalized_block:
                for blk in range(last_finalized_block + 1, latest_block + 1):
                    display_block_events(substrate, blk)
                last_finalized_block = latest_block

        except Exception as e:
            print(f"[READ EXCEPTION]: Pipeline state dropped: {e}")
            substrate = None

        time.sleep(1.0)


if __name__ == "__main__":
    main()
