# go/adminui

Go package that embeds the built admin UI web assets into the gligabao binary (`embed.go`, `//go:embed all:dist`).

## `dist/` is a copy

`go/adminui/dist/` is **not** the source of the UI and is not committed (only its `.gitkeep` is; it keeps `go:embed` compiling on a fresh
checkout, where `Available()` then reports false).

- **Sources and real build output:** `../../admin_ui/` (TypeScript, SCSS, HTML). `npm run build` there writes `admin_ui/dist/`.
- **Copy:** the last step of `admin_ui/build.mjs` copies the finished `admin_ui/dist/` into `go/adminui/dist/` (replacing what was there).
  `python3 ops/build.py admin-ui` (and `./run_build.sh`) run that build; with `--no-admin-ui` both `dist` directories are emptied.
- **Why a copy:** `go:embed` can only embed files inside the Go module (`go/`), and it does not follow symlinks, so it cannot embed
  `admin_ui/dist` directly. Keeping the UI code and its build output together in `admin_ui/` (the frontend is not Go) is why the copy is
  made instead of building into `go/`.

Never edit `go/adminui/dist/` by hand: it is overwritten by the next UI build.
