# oms-memory-mnemopi

Local SQLite memory for [OMS](https://github.com/Oh-My-Soup/oms-next), with full-text, vector, graph, fact and recency recall.

## Use

```bash
oms-next module enable mnemopi --apply
```

- Select it with `memory = "mnemopi"` in `~/.config/oms-next/config.toml`, or `--memory mnemopi`. This is the default when the module is compiled in. `off` disables memory.
- The database is `mnemopi.sqlite` in the data directory: `$XDG_DATA_HOME/oms-next`, or `~/.local/share/oms-next` if that is unset. `--data-dir` overrides it.
- Vectors are computed locally by hashing n-grams, with no embedding service.
- `oms-next` currently logs which exchanges it retained but does not turn them into recallable memories.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` and `oms-engine` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
