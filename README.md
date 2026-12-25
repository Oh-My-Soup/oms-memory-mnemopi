# oms-memory-mnemopi

Local SQLite memory for [OMS](https://github.com/Oh-My-Soup/oms-next), with full-text, vector, graph, fact and recency recall.

## Use

```bash
oms-next module enable mnemopi --apply
```

- Select it with `memory = "mnemopi"` in `~/.config/oms-next/config.toml`, or `--memory mnemopi`. This is the default when the module is compiled in. `off` disables memory.
- The database is `mnemopi.sqlite` in the data directory: `$XDG_DATA_HOME/oms-next`, or `~/.local/share/oms-next` if that is unset. On Windows it is `%LOCALAPPDATA%\oms-next`. `--data-dir` overrides it.
- Vectors are computed locally by hashing n-grams, with no embedding service.
- What you and the assistant say in a session is stored for the project, and later sessions of the same project recall the parts that match a prompt. A prompt gets at most five such messages.
- At most 2 KiB of a message and the newest 4,000 messages of a project are kept. Tool output from retained exchanges is logged but not automatically recalled; memories stored explicitly via `memory_retain` are recalled with an `"The assistant noted in an earlier session:"` attribution prefix.
- Deleting the memory of a project removes its rows and overwrites their bytes in the database, the full-text index and the write-ahead log.
- Forgetting a single memory does the same for its text and everything derived from it. An empty entry with the audit trail stays, so that the memory does not come back.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
