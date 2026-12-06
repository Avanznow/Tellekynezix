# Avatar Ticket #70 — Hybrid key exchange

This example combines X25519 and ML-KEM-768, derives separate client and
server write keys with HKDF-SHA256, and demonstrates an authenticated
ChaCha20-Poly1305 echo over loopback TCP. Both peers use the same randomly
generated pre-shared key for each benchmark run.

## Run the tests and benchmark

From the repository root, with the Python environment activated and
`OQS_INSTALL_PATH` set to the native liboqs installation:

```bash
python -m unittest discover -s quantum-security -v
python quantum-security/benchmark.py \
  --iterations 100 --payload-bytes 4096
```

## Codespaces benchmark results

100 measured runs after 5 warm-up runs, using a 4 KiB payload over loopback TCP.

| Operation | Median (µs) | p95 (µs) |
| --- | ---: | ---: |
| Serialize and parse both handshake messages | 8.82 | 12.09 |
| Plain TCP echo round trip | 139.89 | 220.18 |
| Hybrid handshake round trip | 653.85 | 842.93 |
| Encrypted echo round trip, including handshake | 770.36 | 950.45 |

Encrypted echo throughput was **9.77 MiB/s**, counting application payload bytes
sent and returned. TCP connection setup was outside the timed intervals.